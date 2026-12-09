#define TEST_MPI // initialize MPI in the acutest main()
#include <acutest.h>

#ifdef GKYL_HAVE_MPI

#include <math.h>
#include <mpi.h>
#include <stc/cstr.h>

#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_comm_io.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_mpi_comm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rrobin_decomp.h>
#include <gkyl_util.h>

static void
mpi_0_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});

  TEST_CHECK(strcmp(comm->id, "mpi_comm") == 0);
  TEST_CHECK(false == comm->has_decomp);

  int rank;
  gkyl_comm_get_rank(comm, &rank);
  int m_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &m_rank);
  TEST_CHECK(rank == m_rank);

  int sz;
  gkyl_comm_get_size(comm, &sz);
  TEST_CHECK(sz == m_sz);

  gkyl_comm_release(comm);
}

static void
mpi_1_ho()
{
  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){100, 100});

  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);

  int cuts[] = {m_sz, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &range);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  TEST_CHECK(comm->has_decomp);

  int rank;
  gkyl_comm_get_rank(comm, &rank);
  int m_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &m_rank);
  TEST_CHECK(rank == m_rank);

  int sz;
  gkyl_comm_get_size(comm, &sz);
  TEST_CHECK(sz == m_sz);

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

static void
mpi_n2_allreduce_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 2) {
    return;
  }

  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){100, 100});

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &range);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int m_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &m_rank);

  double vals[2];
  if (m_rank == 0) {
    vals[0] = 1.0;
    vals[1] = 2.0;
  }
  if (m_rank == 1) {
    vals[0] = 3.0;
    vals[1] = -1.0;
  }

  double v_max[2], v_min[2], v_sum[2];

  gkyl_comm_allreduce(comm, GKYL_DOUBLE, GKYL_MAX, 2, vals, v_max);
  TEST_CHECK(v_max[0] == 3.0);
  TEST_CHECK(v_max[1] == 2.0);

  gkyl_comm_allreduce(comm, GKYL_DOUBLE, GKYL_MIN, 2, vals, v_min);
  TEST_CHECK(v_min[0] == 1.0);
  TEST_CHECK(v_min[1] == -1.0);

  gkyl_comm_allreduce(comm, GKYL_DOUBLE, GKYL_SUM, 2, vals, v_sum);
  TEST_CHECK(v_sum[0] == 4.0);
  TEST_CHECK(v_sum[1] == 1.0);

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
}

static void
mpi_n2_allgather_1d_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 2) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_range global;
  gkyl_range_init(&global, 1, (int[]){1}, (int[]){10});

  int cuts[] = {2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(global.ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr_local = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr_local, 200005.0);
  struct gkyl_array *arr_global = gkyl_array_new(GKYL_DOUBLE, 1, global.volume);
  gkyl_array_clear(arr_global, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr_local, idx);
    f[0] = idx + 10.0 * rank;
  }

  gkyl_comm_array_allgather(comm, &local, &global, arr_local, arr_global);

  struct gkyl_range_iter iter_global;
  gkyl_range_iter_init(&iter_global, &global);
  while (gkyl_range_iter_next(&iter_global)) {
    long idx = gkyl_range_idx(&global, iter_global.idx);
    double *f = gkyl_array_fetch(arr_global, idx);
    // first 5 entries are 1-5, second 5 entries are 11-15
    if (idx < local.volume) {
      TEST_CHECK(idx + 1.0 == f[0]);
    } else {
      TEST_CHECK(idx + 6.0 == f[0]);
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr_local);
  gkyl_array_release(arr_global);
}

static void
mpi_n4_allgather_2d_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 4) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // create global range
  int cells[] = {10, 10};
  struct gkyl_range global;
  gkyl_create_global_range(2, cells, &global);

  int cuts[] = {2, 2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr_local = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr_local, 200005.0);
  struct gkyl_array *arr_global = gkyl_array_new(GKYL_DOUBLE, 1, global.volume);
  gkyl_array_clear(arr_global, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr_local, idx);
    f[0] = iter.idx[0] + iter.idx[1] * (rank + 1.0) + 10.0 * rank;
  }

  gkyl_comm_array_allgather(comm, &local, &global, arr_local, arr_global);

  struct gkyl_range_iter iter_global;
  gkyl_range_iter_init(&iter_global, &global);
  while (gkyl_range_iter_next(&iter_global)) {
    long idx = gkyl_range_idx(&global, iter_global.idx);
    double *f = gkyl_array_fetch(arr_global, idx);
    // check value of {2, 2} decomp organized as
    // rank 0 owns {1, 1} to {5, 5}
    // rank 1 owns {1, 6} to {5, 10}
    // rank 2 owns {6, 1} to {10, 5}
    // rank 3 owns {6, 6} to {10, 10}
    double val;
    if (iter_global.idx[0] <= cells[0] / cuts[0] && iter_global.idx[1] <= cells[1] / cuts[1]) {
      val = iter_global.idx[0] + iter_global.idx[1];
    } else if (iter_global.idx[0] <= cells[0] / cuts[0] &&
               iter_global.idx[1] > cells[1] / cuts[1]) {
      val = iter_global.idx[0] + iter_global.idx[1] * 2.0 + 10.0;
    } else if (iter_global.idx[0] > cells[0] / cuts[0] &&
               iter_global.idx[1] <= cells[1] / cuts[1]) {
      val = iter_global.idx[0] + iter_global.idx[1] * 3.0 + 20.0;
    } else {
      val = iter_global.idx[0] + iter_global.idx[1] * 4.0 + 30.0;
    }
    TEST_CHECK(val == f[0]);
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr_local);
  gkyl_array_release(arr_global);
}

static void
mpi_n2_allgather_1d_host_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 2) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_range global;
  gkyl_range_init(&global, 1, (int[]){1}, (int[]){10});

  int cuts[] = {2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(global.ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr_local = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr_local, 200005.0);
  struct gkyl_array *arr_global = gkyl_array_new(GKYL_DOUBLE, 1, global.volume);
  gkyl_array_clear(arr_global, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr_local, idx);
    f[0] = idx + 10.0 * rank;
  }

  gkyl_comm_array_allgather_host(comm, &local, &global, arr_local, arr_global);

  struct gkyl_range_iter iter_global;
  gkyl_range_iter_init(&iter_global, &global);
  while (gkyl_range_iter_next(&iter_global)) {
    long idx = gkyl_range_idx(&global, iter_global.idx);
    double *f = gkyl_array_fetch(arr_global, idx);
    // first 5 entries are 1-5, second 5 entries are 11-15
    if (idx < local.volume) {
      TEST_CHECK(idx + 1.0 == f[0]);
    } else {
      TEST_CHECK(idx + 6.0 == f[0]);
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr_local);
  gkyl_array_release(arr_global);
}

static void
mpi_n4_allgather_2d_host_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 4) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // create global range
  int cells[] = {10, 10};
  struct gkyl_range global;
  gkyl_create_global_range(2, cells, &global);

  int cuts[] = {2, 2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr_local = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr_local, 200005.0);
  struct gkyl_array *arr_global = gkyl_array_new(GKYL_DOUBLE, 1, global.volume);
  gkyl_array_clear(arr_global, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr_local, idx);
    f[0] = iter.idx[0] + iter.idx[1] * (rank + 1.0) + 10.0 * rank;
  }

  gkyl_comm_array_allgather_host(comm, &local, &global, arr_local, arr_global);

  struct gkyl_range_iter iter_global;
  gkyl_range_iter_init(&iter_global, &global);
  while (gkyl_range_iter_next(&iter_global)) {
    long idx = gkyl_range_idx(&global, iter_global.idx);
    double *f = gkyl_array_fetch(arr_global, idx);
    // check value of {2, 2} decomp organized as
    // rank 0 owns {1, 1} to {5, 5}
    // rank 1 owns {1, 6} to {5, 10}
    // rank 2 owns {6, 1} to {10, 5}
    // rank 3 owns {6, 6} to {10, 10}
    double val;
    if (iter_global.idx[0] <= cells[0] / cuts[0] && iter_global.idx[1] <= cells[1] / cuts[1]) {
      val = iter_global.idx[0] + iter_global.idx[1];
    } else if (iter_global.idx[0] <= cells[0] / cuts[0] &&
               iter_global.idx[1] > cells[1] / cuts[1]) {
      val = iter_global.idx[0] + iter_global.idx[1] * 2.0 + 10.0;
    } else if (iter_global.idx[0] > cells[0] / cuts[0] &&
               iter_global.idx[1] <= cells[1] / cuts[1]) {
      val = iter_global.idx[0] + iter_global.idx[1] * 3.0 + 20.0;
    } else {
      val = iter_global.idx[0] + iter_global.idx[1] * 4.0 + 30.0;
    }
    TEST_CHECK(val == f[0]);
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr_local);
  gkyl_array_release(arr_global);
}

// Allgather with a decomposition that does not split the cells evenly, so
// ranks contribute different numbers of cells. The first component depends
// only on the global cell and the second records the rank that owns it.
static void
mpi_allgather_uneven_test(int ndim, const int *cells, const int *cuts, bool use_host)
{
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_range global;
  gkyl_create_global_range(ndim, cells, &global);

  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    nghost[d] = 1;
  }
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr_local = gkyl_array_new(GKYL_DOUBLE, 2, local_ext.volume);
  gkyl_array_clear(arr_local, 200005.0);
  struct gkyl_array *arr_global = gkyl_array_new(GKYL_DOUBLE, 2, global.volume);
  gkyl_array_clear(arr_global, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(arr_local, gkyl_range_idx(&local, iter.idx));
    f[0] = gkyl_range_idx(&global, iter.idx) + 1.0;
    f[1] = -(rank + 1.0);
  }

  if (use_host) {
    gkyl_comm_array_allgather_host(comm, &local, &global, arr_local, arr_global);
  } else {
    gkyl_comm_array_allgather(comm, &local, &global, arr_local, arr_global);
  }

  gkyl_range_iter_init(&iter, &global);
  while (gkyl_range_iter_next(&iter)) {
    long gidx = gkyl_range_idx(&global, iter.idx);
    const double *f = gkyl_array_cfetch(arr_global, gidx);

    int owner = -1;
    for (int r = 0; r < decomp->ndecomp; ++r) {
      if (gkyl_range_contains_idx(&decomp->ranges[r], iter.idx)) {
        owner = r;
      }
    }

    TEST_CHECK(gidx + 1.0 == f[0]);
    TEST_MSG("rank:%d | gidx=%ld | Expected: %g | Produced: %g", rank, gidx, gidx + 1.0, f[0]);
    TEST_CHECK(-(owner + 1.0) == f[1]);
    TEST_MSG(
      "rank:%d | gidx=%ld | Expected owner: %d | Produced: %g", rank, gidx, owner, -f[1] - 1.0
    );
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr_local);
  gkyl_array_release(arr_global);
}

static void
mpi_allgather_uneven_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);

  for (int h = 0; h < 2; ++h) {
    bool use_host = h == 1;
    // One cell more than two per rank along the cut direction.
    mpi_allgather_uneven_test(1, (int[]){2 * m_sz + 1}, (int[]){m_sz}, use_host);
    mpi_allgather_uneven_test(2, (int[]){2 * m_sz + 1, 3}, (int[]){m_sz, 1}, use_host);
    mpi_allgather_uneven_test(2, (int[]){3, 2 * m_sz + 1}, (int[]){1, m_sz}, use_host);
    if (m_sz == 4) {
      // Uneven in both directions.
      mpi_allgather_uneven_test(2, (int[]){7, 5}, (int[]){2, 2}, use_host);
    }
  }
}

static void
mpi_n2_sync_1d_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 2) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){10});

  int cuts[] = {2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = false,
  });

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);
    f[0] = iter.idx[0];
  }

  gkyl_comm_array_sync(comm, &local, &local_ext, arr);

  struct gkyl_range in_range; // interior, including ghost cells
  gkyl_sub_range_intersect(&in_range, &local_ext, &range);

  gkyl_range_iter_init(&iter, &in_range);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&in_range, iter.idx);
    const double *f = gkyl_array_cfetch(arr, idx);

    TEST_CHECK(iter.idx[0] == f[0]);
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_n4_sync_2d(bool use_corners)
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 4) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){10, 10});

  int cuts[] = {2, 2};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = use_corners,
  });

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_range local_x, local_ext_x, local_y, local_ext_y;
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){1, 0}, &local_ext_x, &local_x);

  gkyl_create_ranges(&decomp->ranges[rank], (int[]){0, 1}, &local_ext_y, &local_y);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 2, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  gkyl_comm_barrier(comm);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);
    f[0] = iter.idx[0];
    f[1] = iter.idx[1];
  }

  gkyl_comm_array_sync(comm, &local, &local_ext, arr);

  struct gkyl_range in_range; // interior, including ghost cells
  gkyl_sub_range_intersect(&in_range, &local_ext, &range);

  gkyl_range_iter_init(&iter, &in_range);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&in_range, iter.idx);
    const double *f = gkyl_array_cfetch(arr, idx);

    if (use_corners) {
      TEST_CHECK(iter.idx[0] == f[0]);
      TEST_CHECK(iter.idx[1] == f[1]);
    } else {
      // excludes corners
      if (gkyl_range_contains_idx(&local_ext_x, iter.idx) ||
          gkyl_range_contains_idx(&local_ext_y, iter.idx)) {
        TEST_CHECK(iter.idx[0] == f[0]);
        TEST_CHECK(iter.idx[1] == f[1]);
      }
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

void
mpi_n4_sync_2d_no_corner_ho()
{
  mpi_n4_sync_2d(false);
}
void
mpi_n4_sync_2d_use_corner_ho()
{
  mpi_n4_sync_2d(true);
}

static void
mpi_n4_sync_1x1v_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 4) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_range range;
  gkyl_range_init(&range, 1, (int[]){1}, (int[]){512});

  int cuts[] = {m_sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(1, cuts, &range);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  struct gkyl_range vrange;
  gkyl_range_init(&vrange, 1, (int[]){1}, (int[]){64});

  struct gkyl_rect_decomp *ext_decomp = gkyl_rect_decomp_extended_new(&vrange, decomp);

  int nghost[] = {1, 0};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&ext_decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_comm *ext_comm = gkyl_comm_extend_comm(comm, &vrange);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 2, local_ext.volume);
  gkyl_array_clear(arr, 200005);
  gkyl_comm_barrier(comm);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);
    f[0] = iter.idx[0];
    f[1] = iter.idx[1];
  }

  gkyl_comm_array_sync(ext_comm, &local, &local_ext, arr);

  struct gkyl_range in_range; // interior, including ghost cells
  gkyl_sub_range_intersect(&in_range, &local_ext, &ext_decomp->parent_range);

  gkyl_range_iter_init(&iter, &in_range);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&in_range, iter.idx);
    const double *f = gkyl_array_cfetch(arr, idx);

    TEST_CHECK(iter.idx[0] == f[0]);
    TEST_CHECK(iter.idx[1] == f[1]);
  }

  gkyl_array_release(arr);
  gkyl_comm_release(ext_comm);
  gkyl_rect_decomp_release(ext_decomp);
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp);
}

static void
mpi_n1_per_sync_2d_tests(int num_per_dirs, int *per_dirs)
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 1) {
    return;
  }

  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){4, 4});

  int cuts[] = {1, 1};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.decomp = decomp, .mpi_comm = MPI_COMM_WORLD});

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_range local_x[2], local_ext_x[2];
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){nghost[0], 0}, &local_ext_x[0], &local_x[0]);

  gkyl_create_ranges(&decomp->ranges[rank], (int[]){0, nghost[1]}, &local_ext_x[1], &local_x[1]);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);

    for (int d = 0; d < local.ndim; ++d) {
      f[d] = iter.idx[d];
    }
  }

  gkyl_comm_array_per_sync(comm, &local, &local_ext, num_per_dirs, per_dirs, arr);

  int idx[GKYL_MAX_DIM] = {0};
  int count = 0;

  for (int id = 0; id < num_per_dirs; ++id) {
    int d = per_dirs[id];
    int ncell = gkyl_range_shape(&local, d);

    gkyl_range_iter_init(&iter, &local_ext_x[d]);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&local, iter.idx)) {
        long lidx = gkyl_range_idx(&local_ext, iter.idx);

        for (int n = 0; n < local.ndim; ++n) {
          idx[n] = iter.idx[n];
        }
        if (idx[d] > local.upper[d]) {
          idx[d] = idx[d] - ncell;
        } else {
          idx[d] = idx[d] + ncell;
        }

        const double *f = gkyl_array_cfetch(arr, lidx);
        for (int n = 0; n < local.ndim; ++n) {
          TEST_CHECK(idx[n] == f[n]);
          TEST_MSG(
            "rank:%d | At idx=(%d,%d) | Expected: %d | Produced: %.13e", rank, iter.idx[0],
            iter.idx[1], idx[n], f[n]
          );
        }
      }
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_n1_per_sync_2d_ho()
{
  int per_dirs_0[] = {0};
  int per_dirs_1[] = {1};
  int per_dirs_01[] = {0, 1};

  mpi_n1_per_sync_2d_tests(1, per_dirs_0);
  mpi_n1_per_sync_2d_tests(1, per_dirs_1);
  mpi_n1_per_sync_2d_tests(2, per_dirs_01);

  mpi_n1_per_sync_2d_tests(1, per_dirs_0);
  mpi_n1_per_sync_2d_tests(1, per_dirs_1);
  mpi_n1_per_sync_2d_tests(2, per_dirs_01);
}

static void
mpi_n2_per_sync_2d_tests(int *cuts, int num_per_dirs, int *per_dirs)
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 2) {
    return;
  }

  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){4, 4});

  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.decomp = decomp, .mpi_comm = MPI_COMM_WORLD});

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_range local_x[2], local_ext_x[2];
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){nghost[0], 0}, &local_ext_x[0], &local_x[0]);

  gkyl_create_ranges(&decomp->ranges[rank], (int[]){0, nghost[1]}, &local_ext_x[1], &local_x[1]);

  // Redefine local_ext_x so it's local shifted in the right direction
  // so it covers the ghost cells of interest.
  int decomp_dir = cuts[0] > 1 ? 0 : 1;
  int delta[] = {0, 0};
  delta[decomp_dir] = 2 * rank - 1;
  struct gkyl_range local_ext_x_shifted;
  gkyl_range_shift(&local_ext_x_shifted, &local_ext_x[decomp_dir], delta);
  gkyl_sub_range_init(
    &local_ext_x[decomp_dir], &local_ext, local_ext_x_shifted.lower, local_ext_x_shifted.upper
  );

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, range.ndim, local_ext.volume);
  gkyl_array_clear(arr, 200005);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, idx);

    for (int d = 0; d < local.ndim; ++d) {
      f[d] = iter.idx[d];
    }
  }

  gkyl_comm_array_per_sync(comm, &local, &local_ext, num_per_dirs, per_dirs, arr);

  int idx[GKYL_MAX_DIM] = {0};
  int count = 0;

  for (int id = 0; id < num_per_dirs; ++id) {
    int d = per_dirs[id];
    int ncell = gkyl_range_shape(&range, d);

    gkyl_range_iter_init(&iter, &local_ext_x[d]);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&local, iter.idx)) {
        long lidx = gkyl_range_idx(&local_ext, iter.idx);

        for (int n = 0; n < local.ndim; ++n) {
          idx[n] = iter.idx[n];
        }

        if (idx[d] > local.upper[d]) {
          idx[d] = idx[d] - ncell;
        } else if (idx[d] < local.lower[d]) {
          idx[d] = idx[d] + ncell;
        }

        const double *f = gkyl_array_cfetch(arr, lidx);
        for (int n = 0; n < local.ndim; ++n) {
          TEST_CHECK(idx[n] == f[n]);
          TEST_MSG(
            "rank:%d | At idx=(%d,%d) | Expected: %d | Produced: %.13e", rank, iter.idx[0],
            iter.idx[1], idx[n], f[n]
          );
        }
      }
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_per_sync_corner_2d(int nrank, int cuts[])
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != nrank) {
    return;
  }

  struct gkyl_range range;
  gkyl_range_init(&range, 2, (int[]){1, 1}, (int[]){10, 10});

  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .decomp = decomp,
    .mpi_comm = MPI_COMM_WORLD,
    .sync_corners = true,
  });

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear_range(arr, 1.5, &local);

  gkyl_comm_array_sync(comm, &local, &local_ext, arr);
  gkyl_comm_array_per_sync(comm, &local, &local_ext, 2, (int[]){0, 1}, arr);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *d = gkyl_array_cfetch(arr, gkyl_range_idx(&local_ext, iter.idx));
    TEST_CHECK(d[0] == 1.5);
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_n1_per_sync_corner_2d_ho(void)
{
  mpi_per_sync_corner_2d(1, (int[]){1, 1});
}
static void
mpi_n2_per_sync_corner_2d_ho(void)
{
  mpi_per_sync_corner_2d(2, (int[]){2, 1});
}
static void
mpi_n4_per_sync_corner_2d_ho(void)
{
  mpi_per_sync_corner_2d(4, (int[]){2, 2});
}

static void
mpi_n2_per_sync_2d_ho()
{
  int cuts_21[] = {2, 1};
  int cuts_12[] = {1, 2};
  int per_dirs_0[] = {0};
  int per_dirs_1[] = {1};
  int per_dirs_01[] = {0, 1};

  mpi_n2_per_sync_2d_tests(cuts_21, 1, per_dirs_0);
  mpi_n2_per_sync_2d_tests(cuts_21, 1, per_dirs_1);
  mpi_n2_per_sync_2d_tests(cuts_21, 2, per_dirs_01);

  mpi_n2_per_sync_2d_tests(cuts_12, 1, per_dirs_0);
  mpi_n2_per_sync_2d_tests(cuts_12, 1, per_dirs_1);
  mpi_n2_per_sync_2d_tests(cuts_12, 2, per_dirs_01);
}

static void
mpi_per_sync_corner_3d(int nrank, int cuts[])
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != nrank) {
    return;
  }

  struct gkyl_range range;
  gkyl_range_init(&range, 3, (int[]){1, 1, 1}, (int[]){10, 10, 10});

  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range);

  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .decomp = decomp,
    .mpi_comm = MPI_COMM_WORLD,
    .sync_corners = true,
  });

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int nghost[] = {1, 1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear_range(arr, 10.5, &local_ext);
  gkyl_array_clear_range(arr, 1.5, &local);

  gkyl_comm_array_sync(comm, &local, &local_ext, arr);
  gkyl_comm_array_per_sync(comm, &local, &local_ext, 3, (int[]){0, 1, 2}, arr);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const double *d = gkyl_array_cfetch(arr, gkyl_range_idx(&local_ext, iter.idx));
    if (!TEST_CHECK(d[0] == 1.5)) {
      TEST_MSG(
        "3D periodic sync failed on rank %d (%d,%d,%d). Expected %g. Got %g\n", rank, iter.idx[0],
        iter.idx[1], iter.idx[2], 1.5, d[0]
      );
    }
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_n1_per_sync_corner_3d_ho(void)
{
  mpi_per_sync_corner_3d(1, (int[]){1, 1, 1});
}
static void
mpi_n2_per_sync_corner_3d_ho(void)
{
  mpi_per_sync_corner_3d(2, (int[]){2, 1, 1});
}
static void
mpi_n4_per_sync_corner_3d_ho(void)
{
  mpi_per_sync_corner_3d(4, (int[]){2, 1, 2});
}
static void
mpi_n8_per_sync_corner_3d_ho(void)
{
  mpi_per_sync_corner_3d(8, (int[]){2, 2, 2});
}
static void
mpi_n27_per_sync_corner_3d_ho(void)
{
  mpi_per_sync_corner_3d(27, (int[]){3, 3, 3});
}

/* static void */
/* mpi_n2_array_send_irecv_1d_ho() */
/* { */
/*   int m_sz; */
/*   MPI_Comm_size(MPI_COMM_WORLD, &m_sz); */
/*   if (m_sz != 2) return; */

/*   int rank; */
/*   MPI_Comm_rank(MPI_COMM_WORLD, &rank); */

/*   struct gkyl_range range; */
/*   gkyl_range_init(&range, 1, (int[]) { 1 }, (int[]) { 10 }); */

/*   int cuts[] = { 2 }; */
/*   struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range); */

/*   struct gkyl_comm *comm = gkyl_mpi_comm_new( &(struct gkyl_mpi_comm_inp) { */
/*       .mpi_comm = MPI_COMM_WORLD, */
/*       .decomp = decomp, */
/*       .sync_corners = false, */
/*     } */
/*   ); */

/*   double sendval = rank==0? 20005. : 30005.; */
/*   double recvval = rank==0? 30005. : 20005.; */

/*   // Assume the range is not decomposed.  */
/*   struct gkyl_array *arrA = gkyl_array_new(GKYL_DOUBLE, 1, range.volume); */
/*   struct gkyl_array *arrB = gkyl_array_new(GKYL_DOUBLE, 1, range.volume); */
/*   gkyl_array_clear(arrA, sendval*(1-rank)); */
/*   gkyl_array_clear(arrB, sendval*rank); */

/*   struct gkyl_array *recvbuff = rank==0? arrB : arrA; */
/*   struct gkyl_array *sendbuff = rank==0? arrA : arrB; */

/*   struct gkyl_comm_state *cstate = gkyl_comm_state_new(comm); */
/*   int tag = 13; */
/*   // Post irecv before send. */
/*   gkyl_comm_array_irecv(comm, recvbuff, (rank+1) % 2, tag, cstate); */
/*   gkyl_comm_array_send(comm, sendbuff, (rank+1) % 2, tag); */
/*   gkyl_comm_state_wait(comm, cstate); */

/*   struct gkyl_range_iter iter; */
/*   gkyl_range_iter_init(&iter, &range); */
/*   while (gkyl_range_iter_next(&iter)) { */
/*     long idx = gkyl_range_idx(&range, iter.idx); */
/*     const double *f = gkyl_array_cfetch(recvbuff, idx); */
/*     TEST_CHECK( f[0] == recvval ); */
/*   } */

/*   gkyl_comm_barrier(comm); */

/*   gkyl_comm_state_release(comm, cstate); */
/*   gkyl_array_release(arrA); */
/*   gkyl_array_release(arrB); */
/*   gkyl_rect_decomp_release(decomp); */
/*   gkyl_comm_release(comm); */
/* } */

/* static void */
/* mpi_n2_array_isend_irecv_2d_ho() */
/* { */
/*   int m_sz; */
/*   MPI_Comm_size(MPI_COMM_WORLD, &m_sz); */
/*   if (m_sz != 2) return; */

/*   int rank; */
/*   MPI_Comm_rank(MPI_COMM_WORLD, &rank); */

/*   struct gkyl_range range; */
/*   gkyl_range_init(&range, 2, (int[]) { 1, 1 }, (int[]) { 10, 20 }); */

/*   int cuts[] = { 1, m_sz }; */
/*   struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(range.ndim, cuts, &range); */

/*   struct gkyl_comm *comm = gkyl_mpi_comm_new( &(struct gkyl_mpi_comm_inp) { */
/*       .mpi_comm = MPI_COMM_WORLD, */
/*       .decomp = decomp, */
/*       .sync_corners = false, */
/*     } */
/*   ); */

/*   double sendval = rank==0? 20005. : 30005.; */
/*   double recvval = rank==0? 30005. : 20005.; */

/*   // Assume the range is not decomposed.  */
/*   struct gkyl_array *arrA = gkyl_array_new(GKYL_DOUBLE, 1, range.volume); */
/*   struct gkyl_array *arrB = gkyl_array_new(GKYL_DOUBLE, 1, range.volume); */
/*   gkyl_array_clear(arrA, sendval*(1-rank)); */
/*   gkyl_array_clear(arrB, sendval*rank); */

/*   struct gkyl_array *recvbuff = rank==0? arrB : arrA; */
/*   struct gkyl_array *sendbuff = rank==0? arrA : arrB; */

/*   struct gkyl_comm_state *cstate_s = gkyl_comm_state_new(comm); */
/*   struct gkyl_comm_state *cstate_r = gkyl_comm_state_new(comm); */
/*   int tag = 13; */
/*   // Post irecv before send. */
/*   gkyl_comm_array_irecv(comm, recvbuff, (rank+1) % 2, tag, cstate_r); */
/*   gkyl_comm_array_isend(comm, sendbuff, (rank+1) % 2, tag, cstate_s); */

/*   // Do some other unnecessary work. */
/*   struct gkyl_array *tmp_arr = gkyl_array_new(GKYL_DOUBLE, 3, range.volume); */
/*   gkyl_array_clear(tmp_arr, 13.); */

/*   gkyl_comm_state_wait(comm, cstate_r); */

/*   struct gkyl_range_iter iter; */
/*   gkyl_range_iter_init(&iter, &range); */
/*   while (gkyl_range_iter_next(&iter)) { */
/*     long idx = gkyl_range_idx(&range, iter.idx); */
/*     const double *f = gkyl_array_cfetch(recvbuff, idx); */
/*     TEST_CHECK( f[0] == recvval ); */
/*   } */

/*   gkyl_comm_state_wait(comm, cstate_s); */

/*   gkyl_comm_state_release(comm, cstate_s); */
/*   gkyl_comm_state_release(comm, cstate_r); */
/*   gkyl_array_release(arrA); */
/*   gkyl_array_release(arrB); */
/*   gkyl_rect_decomp_release(decomp); */
/*   gkyl_comm_release(comm); */
/* } */

/* static void */
/* mpi_n4_split_comm_2d_ho() */
/* { */
/*   // Test the use of two gkyl_comm objects simultaneously, mimicing the case */
/*   // where one is used to decompose space and the other species. */
/*   // We sync across the conf communicator, and send/recv across the species */
/*   // comm. */
/*   int m_sz; */
/*   MPI_Comm_size(MPI_COMM_WORLD, &m_sz); */
/*   if (m_sz != 4) return; */

/*   struct gkyl_comm *worldcomm = gkyl_mpi_comm_new( &(struct gkyl_mpi_comm_inp) { */
/*       .mpi_comm = MPI_COMM_WORLD, */
/*       .decomp = 0, */
/*     } */
/*   ); */

/*   struct gkyl_range range; */
/*   gkyl_range_init(&range, 2, (int[]) { 1, 1 }, (int[]) { 10, 20 }); */

/*   int confcuts[] = { 2, 1 }; */
/*   struct gkyl_rect_decomp *confdecomp = gkyl_rect_decomp_new_from_cuts(2, confcuts, &range); */

/*   int worldrank; */
/*   gkyl_comm_get_rank(worldcomm, &worldrank); */

/*   int confcolor = floor(1.0*worldrank/confdecomp->ndecomp); */
/*   struct gkyl_comm *confcomm = gkyl_comm_split_comm(worldcomm, confcolor, confdecomp); */
/*   int confrank; */
/*   gkyl_comm_get_rank(confcomm, &confrank); */

/*   int speciescolor = worldrank % confdecomp->ndecomp; */
/*   struct gkyl_comm *speciescomm = gkyl_comm_split_comm(worldcomm, speciescolor, confdecomp); */
/*   int speciesrank; */
/*   gkyl_comm_get_rank(speciescomm, &speciesrank); */

/*   int nghost[] = { 1, 1 }; */
/*   struct gkyl_range local, local_ext; */
/*   gkyl_create_ranges(&confdecomp->ranges[confrank], nghost, &local_ext, &local); */

/*   struct gkyl_array *arrA = gkyl_array_new(GKYL_DOUBLE, 2, local_ext.volume); */
/*   struct gkyl_array *arrB = gkyl_array_new(GKYL_DOUBLE, 2, local_ext.volume); */
/*   gkyl_array_clear(arrA, 0.); */
/*   gkyl_array_clear(arrB, 0.); */
/*   struct gkyl_array *recvbuff = speciesrank==0? arrB : arrA; */
/*   struct gkyl_array *sendbuff = speciesrank==0? arrA : arrB; */

/*   gkyl_comm_barrier(worldcomm); */

/*   struct gkyl_range_iter iter; */
/*   gkyl_range_iter_init(&iter, &local); */
/*   while (gkyl_range_iter_next(&iter)) { */
/*     long idx = gkyl_range_idx(&local, iter.idx); */
/*     double *f = gkyl_array_fetch(sendbuff, idx); */
/*     f[0] = iter.idx[0]; f[1] = iter.idx[1]; */
/*   } */

/*   // Sync sendbuff array and check results. */
/*   gkyl_comm_array_sync(confcomm, &local, &local_ext, sendbuff); */

/*   struct gkyl_range in_range; // interior, including ghost cells */
/*   gkyl_sub_range_intersect(&in_range, &local_ext, &range); */
/*   struct gkyl_range local_x, local_ext_x, local_y, local_ext_y; */
/*   gkyl_create_ranges(&confdecomp->ranges[confrank], (int[]) {1, 0}, &local_ext_x, &local_x); */
/*   gkyl_create_ranges(&confdecomp->ranges[confrank], (int[]) { 0, 1 }, &local_ext_y, &local_y); */
/*   gkyl_range_iter_init(&iter, &in_range); */
/*   while (gkyl_range_iter_next(&iter)) { */
/*     long idx = gkyl_range_idx(&in_range, iter.idx); */
/*     const double *f = gkyl_array_cfetch(sendbuff, idx); */
/*     // exclude corners */
/*     if (gkyl_range_contains_idx(&local_ext_x, iter.idx) || gkyl_range_contains_idx(&local_ext_y, iter.idx)) { */
/*       TEST_CHECK( iter.idx[0] == f[0] ); */
/*       TEST_CHECK( iter.idx[1] == f[1] ); */
/*     } */
/*   } */

/*   // Now send/recv across species communicator and check results. */
/*   struct gkyl_comm_state *cstate = gkyl_comm_state_new(speciescomm); */
/*   int tag = 13; */
/*   // Post irecv before send. */
/*   gkyl_comm_array_irecv(speciescomm, recvbuff, (speciesrank+1) % 2, tag, cstate); */
/*   gkyl_comm_array_send(speciescomm, sendbuff, (speciesrank+1) % 2, tag); */
/*   gkyl_comm_state_wait(speciescomm, cstate); */

/*   gkyl_range_iter_init(&iter, &in_range); */
/*   while (gkyl_range_iter_next(&iter)) { */
/*     long idx = gkyl_range_idx(&in_range, iter.idx); */
/*     const double *f = gkyl_array_cfetch(recvbuff, idx); */
/*     // exclude corners */
/*     if (gkyl_range_contains_idx(&local_ext_x, iter.idx) || gkyl_range_contains_idx(&local_ext_y, iter.idx)) { */
/*       TEST_CHECK( iter.idx[0] == f[0] ); */
/*       TEST_CHECK( iter.idx[1] == f[1] ); */
/*     } */
/*   } */

/*   gkyl_comm_state_release(speciescomm, cstate); */
/*   gkyl_array_release(arrA); */
/*   gkyl_array_release(arrB); */
/*   gkyl_comm_release(speciescomm); */
/*   gkyl_comm_release(confcomm); */
/*   gkyl_rect_decomp_release(confdecomp); */
/*   gkyl_comm_release(worldcomm); */
/* } */

static void
mpi_n4_create_comm_from_ranks_1_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 4) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});

  int branks[2] = {2, 2};
  bool status = false;

  const struct gkyl_rrobin_decomp *rrd = gkyl_rrobin_decomp_new(m_sz, 2, branks);

  int rb1[4];
  gkyl_rrobin_decomp_getranks(rrd, 0, rb1);

  struct gkyl_comm *comm_b1 = gkyl_comm_create_comm_from_ranks(comm, branks[0], rb1, 0, &status);

  if (rank == rb1[0]) {
    TEST_CHECK(status);
  }
  if (rank == rb1[1]) {
    TEST_CHECK(status);
  }

  if (comm_b1) {
    int sz_b1;
    gkyl_comm_get_size(comm_b1, &sz_b1);
    TEST_CHECK(branks[0] == sz_b1);
  }

  int rb2[4];
  gkyl_rrobin_decomp_getranks(rrd, 1, rb2);

  struct gkyl_comm *comm_b2 = gkyl_comm_create_comm_from_ranks(comm, branks[1], rb2, 0, &status);

  if (rank == rb2[0]) {
    TEST_CHECK(status);
  }
  if (rank == rb2[1]) {
    TEST_CHECK(status);
  }

  if (comm_b2) {
    int sz_b2;
    gkyl_comm_get_size(comm_b2, &sz_b2);
    TEST_CHECK(branks[1] == sz_b2);
  }

  gkyl_rrobin_decomp_release(rrd);
  gkyl_comm_release(comm);
  gkyl_comm_release(comm_b1);
  gkyl_comm_release(comm_b2);
}

static void
mpi_n4_create_comm_from_ranks_2_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  if (m_sz != 4) {
    return;
  }

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});

  int branks[2] = {4, 2};
  bool status = false;

  const struct gkyl_rrobin_decomp *rrd = gkyl_rrobin_decomp_new(m_sz, 2, branks);

  int rb1[4];
  gkyl_rrobin_decomp_getranks(rrd, 0, rb1);

  struct gkyl_comm *comm_b1 = gkyl_comm_create_comm_from_ranks(comm, branks[0], rb1, 0, &status);

  if (rank == rb1[0]) {
    TEST_CHECK(status);
  }
  if (rank == rb1[1]) {
    TEST_CHECK(status);
  }
  if (rank == rb1[2]) {
    TEST_CHECK(status);
  }
  if (rank == rb1[3]) {
    TEST_CHECK(status);
  }

  if (comm_b1) {
    int sz_b1;
    gkyl_comm_get_size(comm_b1, &sz_b1);
    TEST_CHECK(branks[0] == sz_b1);
  }

  int rb2[4];
  gkyl_rrobin_decomp_getranks(rrd, 1, rb2);

  struct gkyl_comm *comm_b2 = gkyl_comm_create_comm_from_ranks(comm, branks[1], rb2, 0, &status);

  if (rank == rb2[0]) {
    TEST_CHECK(status);
  }
  if (rank == rb2[1]) {
    TEST_CHECK(status);
  }

  if (comm_b2) {
    int sz_b2;
    gkyl_comm_get_size(comm_b2, &sz_b2);
    TEST_CHECK(branks[1] == sz_b2);
  }

  gkyl_rrobin_decomp_release(rrd);
  gkyl_comm_release(comm);
  gkyl_comm_release(comm_b1);
  gkyl_comm_release(comm_b2);
}

static void
mpi_bcast_1d_ho()
{
  int bcast_rank = 1;

  int m_sz, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (m_sz == 1) {
    bcast_rank = 0;
  }

  struct gkyl_range global;
  gkyl_range_init(&global, 1, (int[]){1}, (int[]){8 * 27 * 125});

  int cuts[] = {m_sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(global.ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr, 200005.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    f[0] = linidx + 10.0 * rank;
  }

  gkyl_comm_array_bcast(comm, arr, arr, bcast_rank);

  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    TEST_CHECK(linidx + 10.0 * bcast_rank == f[0]);
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_bcast_2d_test(int *cuts)
{
  int bcast_rank = 1;

  int m_sz, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (m_sz == 1) {
    bcast_rank = 0;
  }

  // create global range
  int cells[] = {4 * 9 * 25, 4 * 9 * 25};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_range global;
  gkyl_create_global_range(ndim, cells, &global);

  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr, 200005.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    f[0] = iter.idx[0] + iter.idx[1] * (rank + 1.0) + 10.0 * rank;
  }

  gkyl_comm_array_bcast(comm, arr, arr, bcast_rank);

  struct gkyl_range bcast_rank_local, bcast_rank_local_ext;
  gkyl_create_ranges(&decomp->ranges[bcast_rank], nghost, &bcast_rank_local_ext, &bcast_rank_local);
  gkyl_range_iter_init(&iter, &bcast_rank_local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&bcast_rank_local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    double val = iter.idx[0] + iter.idx[1] * (bcast_rank + 1.0) + 10.0 * bcast_rank;
    TEST_CHECK(val == f[0]);
    TEST_MSG(
      "rank:%d | At idx=(%d,%d) | Expected: %.13e | Produced: %.13e", rank, iter.idx[0],
      iter.idx[1], val, f[0]
    );
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

static void
mpi_bcast_2d_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);

  if (m_sz == 2) {
    int cuts12[] = {1, 2};
    mpi_bcast_2d_test(cuts12);

    int cuts21[] = {2, 1};
    mpi_bcast_2d_test(cuts21);

  } else if (m_sz == 3) {
    int cuts13[] = {1, 3};
    mpi_bcast_2d_test(cuts13);

    int cuts31[] = {3, 1};
    mpi_bcast_2d_test(cuts31);

  } else if (m_sz == 4) {
    int cuts22[] = {2, 2};
    mpi_bcast_2d_test(cuts22);
  }
}

void
mpi_bcast_1d_host_ho()
{
  int bcast_rank = 1;

  int m_sz, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (m_sz == 1) {
    bcast_rank = 0;
  }

  struct gkyl_range global;
  gkyl_range_init(&global, 1, (int[]){1}, (int[]){8 * 27 * 125});

  int cuts[] = {m_sz};
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(global.ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr, 200005.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    f[0] = linidx + 10.0 * rank;
  }

  gkyl_comm_array_bcast_host(comm, arr, arr, bcast_rank);

  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    TEST_CHECK(linidx + 10.0 * bcast_rank == f[0]);
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

void
mpi_bcast_2d_host_test(int *cuts)
{
  int bcast_rank = 1;

  int m_sz, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (m_sz == 1) {
    bcast_rank = 0;
  }

  // create global range
  int cells[] = {4 * 9 * 25, 4 * 9 * 25};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_range global;
  gkyl_create_global_range(ndim, cells, &global);

  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(ndim, cuts, &global);

  struct gkyl_comm *comm =
    gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});

  int nghost[] = {1, 1};
  struct gkyl_range local, local_ext;
  gkyl_create_ranges(&decomp->ranges[rank], nghost, &local_ext, &local);

  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(arr, 200005.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    f[0] = iter.idx[0] + iter.idx[1] * (rank + 1.0) + 10.0 * rank;
  }

  gkyl_comm_array_bcast_host(comm, arr, arr, bcast_rank);

  struct gkyl_range bcast_rank_local, bcast_rank_local_ext;
  gkyl_create_ranges(&decomp->ranges[bcast_rank], nghost, &bcast_rank_local_ext, &bcast_rank_local);
  gkyl_range_iter_init(&iter, &bcast_rank_local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&bcast_rank_local, iter.idx);
    double *f = gkyl_array_fetch(arr, linidx);
    double val = iter.idx[0] + iter.idx[1] * (bcast_rank + 1.0) + 10.0 * bcast_rank;
    TEST_CHECK(val == f[0]);
    TEST_MSG(
      "rank:%d | At idx=(%d,%d) | Expected: %.13e | Produced: %.13e", rank, iter.idx[0],
      iter.idx[1], val, f[0]
    );
  }

  gkyl_rect_decomp_release(decomp);
  gkyl_comm_release(comm);
  gkyl_array_release(arr);
}

void
mpi_bcast_2d_host_ho()
{
  int m_sz;
  MPI_Comm_size(MPI_COMM_WORLD, &m_sz);

  if (m_sz == 2) {
    int cuts12[] = {1, 2};
    mpi_bcast_2d_host_test(cuts12);

    int cuts21[] = {2, 1};
    mpi_bcast_2d_host_test(cuts21);

  } else if (m_sz == 3) {
    int cuts13[] = {1, 3};
    mpi_bcast_2d_host_test(cuts13);

    int cuts31[] = {3, 1};
    mpi_bcast_2d_host_test(cuts31);

  } else if (m_sz == 4) {
    int cuts22[] = {2, 2};
    mpi_bcast_2d_host_test(cuts22);
  }
}

static void
mpi_comm_sync_overlap_check(bool sync_corners, bool use_gpu)
{
  int sz = 1, rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &sz);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int cuts[2] = {sz == 4 ? 2 : sz, sz == 4 ? 2 : 1};
  struct gkyl_range global, loc, ext;
  gkyl_range_init(&global, 2, (int[]){1, 1}, (int[]){8 * cuts[0], 6 * cuts[1]});
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(2, cuts, &global);
  struct gkyl_comm *comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
    .mpi_comm = MPI_COMM_WORLD,
    .decomp = decomp,
    .sync_corners = sync_corners,
  });
  gkyl_create_ranges(&decomp->ranges[rank], (int[]){1, 1}, &ext, &loc);

  struct gkyl_array *init = gkyl_array_new(GKYL_DOUBLE, 3, ext.volume),
                    *ref = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 3, ext.volume) :
                                     gkyl_array_new(GKYL_DOUBLE, 3, ext.volume),
                    *got = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 3, ext.volume) :
                                     gkyl_array_new(GKYL_DOUBLE, 3, ext.volume),
                    *ref_h = gkyl_array_new(GKYL_DOUBLE, 3, ext.volume),
                    *got_h = gkyl_array_new(GKYL_DOUBLE, 3, ext.volume);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &ext);
  while (gkyl_range_iter_next(&it)) {
    double *v = gkyl_array_fetch(init, gkyl_range_idx(&ext, it.idx));
    bool in = gkyl_range_contains_idx(&loc, it.idx);
    for (int c = 0; c < 3; ++c) {
      v[c] = in ? 1000.0 * rank + 10.0 * it.idx[0] + it.idx[1] + 0.1 * c : -1.0;
    }
  }
  gkyl_array_copy(ref, init);
  gkyl_array_copy(got, init);
  TEST_CHECK(0 == gkyl_comm_array_sync_wait(comm)); // wait without begin is a no-op
  TEST_CHECK(0 == gkyl_comm_array_sync(comm, &loc, &ext, ref));
  TEST_CHECK(0 == gkyl_comm_array_sync_begin(comm, &loc, &ext, got));
  gkyl_array_scale_range(got, 2.0, &loc); // interior mutation during overlap
  TEST_CHECK(0 == gkyl_comm_array_sync_wait(comm));
  gkyl_array_copy(ref_h, ref);
  gkyl_array_copy(got_h, got);

  gkyl_range_iter_init(&it, &ext);
  while (gkyl_range_iter_next(&it)) {
    if (!gkyl_range_contains_idx(&loc, it.idx)) {
      long l = gkyl_range_idx(&ext, it.idx);
      const double *a = gkyl_array_cfetch(got_h, l), *b = gkyl_array_cfetch(ref_h, l);
      for (int c = 0; c < 3; ++c) {
        TEST_CHECK(a[c] == b[c]);
      }
    }
  }
  gkyl_array_release(init);
  gkyl_array_release(ref);
  gkyl_array_release(got);
  gkyl_array_release(ref_h);
  gkyl_array_release(got_h);
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp);
}

static void
mpi_comm_sync_overlap_ho()
{
  mpi_comm_sync_overlap_check(false, false);
  mpi_comm_sync_overlap_check(true, false);
}

#ifdef GKYL_HAVE_CUDA
static void
mpi_comm_sync_overlap_dev()
{
  mpi_comm_sync_overlap_check(false, true);
  mpi_comm_sync_overlap_check(true, true);
}
#endif

TEST_LIST = {
  {"mpi_0_ho", mpi_0_ho},
  {"mpi_1_ho", mpi_1_ho},
  {"mpi_n2_allreduce_ho", mpi_n2_allreduce_ho},

  {"mpi_n2_allgather_1d_ho", mpi_n2_allgather_1d_ho},
  {"mpi_n4_allgather_2d_ho", mpi_n4_allgather_2d_ho},

  {"mpi_n2_allgather_1d_host_ho", mpi_n2_allgather_1d_host_ho},
  {"mpi_n4_allgather_2d_host_ho", mpi_n4_allgather_2d_host_ho},
  {"mpi_allgather_uneven_ho", mpi_allgather_uneven_ho},

  {"mpi_n2_sync_1d_ho", mpi_n2_sync_1d_ho},
  {"mpi_n4_sync_2d_no_corner_ho", mpi_n4_sync_2d_no_corner_ho},
  {"mpi_n4_sync_2d_use_corner_ho", mpi_n4_sync_2d_use_corner_ho},
  {"mpi_n4_sync_1x1v_ho", mpi_n4_sync_1x1v_ho},

  {"mpi_n1_per_sync_2d_ho", mpi_n1_per_sync_2d_ho},
  {"mpi_n2_per_sync_2d_ho", mpi_n2_per_sync_2d_ho},

  {"mpi_n1_per_sync_corner_2d_ho", mpi_n1_per_sync_corner_2d_ho},
  {"mpi_n2_per_sync_corner_2d_ho", mpi_n2_per_sync_corner_2d_ho},
  {"mpi_n4_per_sync_corner_2d_ho", mpi_n4_per_sync_corner_2d_ho},

  {"mpi_n1_per_sync_corner_3d_ho", mpi_n1_per_sync_corner_3d_ho},
  {"mpi_n2_per_sync_corner_3d_ho", mpi_n2_per_sync_corner_3d_ho},
  {"mpi_n4_per_sync_corner_3d_ho", mpi_n4_per_sync_corner_3d_ho},
  {"mpi_n8_per_sync_corner_3d_ho", mpi_n8_per_sync_corner_3d_ho},
  {"mpi_n27_per_sync_corner_3d_ho", mpi_n27_per_sync_corner_3d_ho},

  /* {"mpi_n2_array_send_irecv_1d_ho", mpi_n2_array_send_irecv_1d_ho }, */
  /* {"mpi_n2_array_isend_irecv_2d_ho", mpi_n2_array_isend_irecv_2d_ho }, */

  /* {"mpi_n4_split_comm_2d_ho", mpi_n4_split_comm_2d_ho }, */
  {"mpi_n4_create_comm_from_ranks_1_ho", mpi_n4_create_comm_from_ranks_1_ho},
  {"mpi_n4_create_comm_from_ranks_2_ho", mpi_n4_create_comm_from_ranks_2_ho},

  {"mpi_bcast_1d_ho", mpi_bcast_1d_ho},
  {"mpi_bcast_2d_ho", mpi_bcast_2d_ho},

  {"mpi_bcast_1d_host_ho", mpi_bcast_1d_host_ho},
  {"mpi_bcast_2d_host_ho", mpi_bcast_2d_host_ho},
  {"mpi_comm_sync_overlap_ho", mpi_comm_sync_overlap_ho},
#ifdef GKYL_HAVE_CUDA
  {"mpi_comm_sync_overlap_dev", mpi_comm_sync_overlap_dev},
#endif

  {NULL, NULL}
};

#else

// nothing to test if not building with MPI
TEST_LIST = {{NULL, NULL}};

#endif
