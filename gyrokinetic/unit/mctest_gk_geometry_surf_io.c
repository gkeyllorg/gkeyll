// Verify multi-rank layout invariance of MAPC2P geo_surf{0..cdim-1}_*.gkyl
// writes, bit-exact GKYL_GEOMETRY_FROMFILE read-back on CPU/GPU, and field +
// kinetic-species app teardown (UAF checks require MALLOC_PERTURB_/ASan/Valgrind).
#define TEST_MPI
#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_comm.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_null_comm.h>
#include <gkyl_rect_decomp.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif
#ifdef GKYL_HAVE_MPI
#include <gkyl_mpi_comm.h>
#include <mpi.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <dirent.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const struct {
  const char *name;
  size_t off;
} surf_fields[] = {
  {"jacobgeo", offsetof(struct gk_geom_surf, jacobgeo)},
  {"jacobtot_inv", offsetof(struct gk_geom_surf, jacobtot_inv)},
  {"b_i", offsetof(struct gk_geom_surf, b_i)},
  {"cmag", offsetof(struct gk_geom_surf, cmag)},
  {"bmag", offsetof(struct gk_geom_surf, bmag)},
  {"B3", offsetof(struct gk_geom_surf, B3)},
  {"normcurlbhat", offsetof(struct gk_geom_surf, normcurlbhat)},
  {"normals", offsetof(struct gk_geom_surf, normals)},
  {"lenr", offsetof(struct gk_geom_surf, lenr)},
  {"bimpactangle", offsetof(struct gk_geom_surf, bimpactangle)},
  {"deltats", offsetof(struct gk_geom_surf, deltats)}
};
static const int num_surf_fields = (int)(sizeof(surf_fields) / sizeof(surf_fields[0]));

static const struct gkyl_array *
surf_field_get(const struct gk_geom_surf *surf, size_t off)
{
  const struct gkyl_array *arr;
  memcpy(&arr, (const char *)surf + off, sizeof(arr));
  return arr;
}

static void
mpi_barrier_world(void)
{
#ifdef GKYL_HAVE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
}

static int
all_ranks_ok(int local_ok)
{
#ifdef GKYL_HAVE_MPI
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  return global_ok;
#else
  return local_ok;
#endif
}

static void
unlink_prefix_gkyl(const char *prefix)
{
  size_t plen = strlen(prefix);
  DIR *dirp = opendir(".");
  if (!dirp) {
    return;
  }
  for (struct dirent *ent; (ent = readdir(dirp)) != NULL;) {
    const char *nm = ent->d_name;
    size_t nlen = strlen(nm);
    if (nlen > plen + 5 && strncmp(nm, prefix, plen) == 0 && nm[plen] == '-' &&
        strcmp(nm + nlen - 5, ".gkyl") == 0) {
      unlink(nm);
    }
  }
  closedir(dirp);
}

static void
mapc2p_3d(double t, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2], phi = y + 0.15 * z;
  fout[0] = x * cos(phi);
  fout[1] = x * sin(phi);
  fout[2] = z;
}

static void
bfield_3d(double t, const double *xn, double *fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2], phi = y + 0.15 * z;
  double bscale = 1.0 + 0.12 * x + 0.07 * sin(y) + 0.15 * cos(z);
  fout[0] = -0.15 * x * sin(phi) * bscale;
  fout[1] = 0.15 * x * cos(phi) * bscale;
  fout[2] = bscale;
}

static void
const_dist_func(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = 1.0;
}

static bool
double_finite_bit_eq(double lhs, double rhs)
{
  uint64_t lbits = 0, rbits = 0;
  memcpy(&lbits, &lhs, sizeof(lbits));
  memcpy(&rbits, &rhs, sizeof(rbits));
  return (((lbits >> 52) & 0x7ffU) != 0x7ffU) && (lbits == rbits);
}

static void
check_arrays_eq(
  const struct gkyl_array *ref, const struct gkyl_array *act, const struct gkyl_range *rng,
  bool on_gpu, const char *label
)
{
  if (!TEST_CHECK(ref && act && ref->size > 0) ||
      !TEST_CHECK(ref->size == act->size && ref->ncomp == act->ncomp)) {
    return;
  }
  TEST_CHECK(gkyl_array_is_cu_dev(ref) == on_gpu);
  TEST_CHECK(gkyl_array_is_cu_dev(act) == on_gpu);
  struct gkyl_array *ref_ho = on_gpu ? gkyl_array_new(GKYL_DOUBLE, ref->ncomp, ref->size) : 0;
  struct gkyl_array *act_ho = on_gpu ? gkyl_array_new(GKYL_DOUBLE, act->ncomp, act->size) : 0;
  if (on_gpu) {
    gkyl_array_copy(ref_ho, ref);
    gkyl_array_copy(act_ho, act);
  }
  const struct gkyl_array *rview = on_gpu ? ref_ho : ref;
  const struct gkyl_array *aview = on_gpu ? act_ho : act;
  struct gkyl_range lin;
  if (!rng) {
    gkyl_range_init(&lin, 1, (int[]){0}, (int[]){(int)rview->size - 1});
    rng = &lin;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, rng);
  while (gkyl_range_iter_next(&iter)) {
    long idx = gkyl_range_idx(rng, iter.idx);
    const double *rv = gkyl_array_cfetch(rview, idx), *av = gkyl_array_cfetch(aview, idx);
    for (size_t comp = 0; comp < rview->ncomp; ++comp) {
      TEST_CHECK_(
        double_finite_bit_eq(rv[comp], av[comp]), "%s idx=(%d,%d,%d) c=%zu: %.17g vs %.17g", label,
        iter.idx[0], rng->ndim > 1 ? iter.idx[1] : 0, rng->ndim > 2 ? iter.idx[2] : 0, comp,
        rv[comp], av[comp]
      );
    }
  }
  gkyl_array_release(ref_ho);
  gkyl_array_release(act_ho);
}

static void
init_gk_inp(
  struct gkyl_gk *inp, int cdim, const int *cells, const int *cuts, struct gkyl_comm *comm,
  bool use_gpu, const char *name
)
{
  static const double lo[3][3] = {{-1.0, 0.0, 0.0}, {1.0, -1.0, 0.0}, {1.0, -0.5, -1.0}};
  static const double up[3][3] = {{1.0, 0.0, 0.0}, {2.0, 1.0, 0.0}, {2.0, 0.5, 1.0}};
  memset(inp, 0, sizeof(*inp));
  inp->cdim = cdim;
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->geometry.geometry_id = GKYL_GEOMETRY_MAPC2P;
  inp->geometry.mapc2p = mapc2p_3d;
  inp->geometry.bfield_func = bfield_3d;
  inp->geometry.world[0] = (cdim == 1) ? 1.5 : 0.0;
  inp->num_species = 1;
  struct gkyl_gyrokinetic_species *sp = &inp->species[0];
  snprintf(sp->name, sizeof(sp->name), "ion");
  sp->charge = sp->mass = sp->polarization_density = 1.0;
  sp->vdim = 2;
  sp->lower[0] = -1.0;
  sp->upper[0] = sp->upper[1] = 1.0;
  sp->cells[0] = sp->cells[1] = 2;
  sp->projection.proj_id = GKYL_PROJ_FUNC;
  sp->projection.func = const_dist_func;
  sp->collisionless.type = GKYL_GK_COLLISIONLESS_ES;
  for (int idir = 0; idir < cdim; ++idir) {
    inp->lower[idir] = lo[cdim - 1][idir];
    inp->upper[idir] = up[cdim - 1][idir];
    inp->cells[idir] = cells[idir];
    inp->parallelism.cuts[idir] = cuts[idir];
    sp->bcs[2 * idir].dir = sp->bcs[2 * idir + 1].dir = idir;
    sp->bcs[2 * idir].edge = GKYL_LOWER_EDGE;
    sp->bcs[2 * idir + 1].edge = GKYL_UPPER_EDGE;
    sp->bcs[2 * idir].type = sp->bcs[2 * idir + 1].type = GKYL_BC_GK_SPECIES_ZERO_FLUX;
  }
  inp->field.zero_init_field = inp->field.is_static = true;
  inp->parallelism.use_gpu = use_gpu;
  inp->parallelism.comm = comm;
  snprintf(inp->name, sizeof(inp->name), "%s", name);
}

static void
run_surf_io_test(int cdim, bool use_gpu)
{
  int rank = 0, nranks = 1;
#ifdef GKYL_HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
#endif

#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    int ndev = 0;
    int dev_ok = (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0);
    TEST_CHECK(dev_ok);
    if (!all_ranks_ok(dev_ok)) {
      return;
    }
#if defined(GKYL_HAVE_MPI) && defined(GKYL_HAVE_NCCL)
    MPI_Comm shm_comm;
    int local_rank = 0, local_size = 1;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
    MPI_Comm_rank(shm_comm, &local_rank);
    MPI_Comm_size(shm_comm, &local_size);
    MPI_Comm_free(&shm_comm);
    // NCCL rejects sharing one GPU across multiple ranks on a node; skip cleanly.
    if (!all_ranks_ok(ndev >= local_size)) {
      return;
    }
    dev_ok = (cudaSetDevice(local_rank) == cudaSuccess);
#elif defined(GKYL_HAVE_MPI)
    if (nranks > 1) {
      return;
    }
    dev_ok = (cudaSetDevice(0) == cudaSuccess);
#else
    dev_ok = (cudaSetDevice(0) == cudaSuccess);
#endif
    TEST_CHECK(dev_ok);
    if (!all_ranks_ok(dev_ok)) {
      return;
    }
  }
#endif

  int par_dir = cdim - 1;
  int cells[GKYL_MAX_CDIM] = {4, 4, 4}, cuts[GKYL_MAX_CDIM] = {1, 1, 1};
  cuts[par_dir] = nranks;
  cells[par_dir] = cells[par_dir] < 2 * nranks ? 2 * nranks : cells[par_dir];

  struct gkyl_range global_rng;
  gkyl_range_init(&global_rng, cdim, (int[]){1, 1, 1}, cells);
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(cdim, cuts, &global_rng);
  struct gkyl_comm *comm = 0;
  if (use_gpu) {
#if defined(GKYL_HAVE_MPI) && defined(GKYL_HAVE_NCCL)
    comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){
      .mpi_comm = MPI_COMM_WORLD,
      .decomp = decomp,
      .device_set = true,
    });
#else
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp, .use_gpu = true});
#endif
  } else {
#ifdef GKYL_HAVE_MPI
    comm =
      gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD, .decomp = decomp});
#else
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp, .use_gpu = false});
#endif
  }

  int pid = (int)getpid();
#ifdef GKYL_HAVE_MPI
  MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
  const char *mode_tag = use_gpu ? "dev" : "ho";
  char name_mp[128];
  snprintf(name_mp, sizeof(name_mp), "mctest_gsurf_%s_%dx_p%d", mode_tag, cdim, pid);

  struct gkyl_gk *inp = gkyl_calloc(1, sizeof(*inp));
  init_gk_inp(inp, cdim, cells, cuts, comm, use_gpu, name_mp);

  // 1. Construct analytical geometry (writes geo_surf{0..cdim-1}_*.gkyl).
  gkyl_gyrokinetic_app *app_ref = gkyl_gyrokinetic_app_new(inp);
  int ref_ok = (app_ref != 0);
  TEST_CHECK(ref_ok);

  struct gkyl_gk *inp_ff = 0;
  gkyl_gyrokinetic_app *app_ff = 0;

  if (all_ranks_ok(ref_ok)) {
    mpi_barrier_world();
    // 2. Rank 0 checks untouched multi-rank files against a 1-rank null_comm run.
    if (rank == 0) {
      int cuts1[GKYL_MAX_CDIM] = {1, 1, 1};
      struct gkyl_rect_decomp *decomp1 = gkyl_rect_decomp_new_from_cuts(cdim, cuts1, &global_rng);
      struct gkyl_comm *comm1 =
        gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = decomp1, .use_gpu = use_gpu});
      char name_1r[128];
      snprintf(name_1r, sizeof(name_1r), "mctest_gsurf1r_%s_%dx_p%d", mode_tag, cdim, pid);
      struct gkyl_gk *inp1 = gkyl_calloc(1, sizeof(*inp1));
      init_gk_inp(inp1, cdim, cells, cuts1, comm1, use_gpu, name_1r);
      gkyl_gyrokinetic_app *app_1r = gkyl_gyrokinetic_app_new(inp1);
      if (TEST_CHECK(app_1r != 0)) {
        for (int dir = 0; dir < cdim; ++dir) {
          for (int iq = 0; iq < num_surf_fields; ++iq) {
            char f_mp[256], f_1r[256], lbl[128];
            const char *fname = surf_fields[iq].name;
            snprintf(f_mp, sizeof(f_mp), "%s-geo_surf%d_%s.gkyl", name_mp, dir, fname);
            snprintf(f_1r, sizeof(f_1r), "%s-geo_surf%d_%s.gkyl", name_1r, dir, fname);
            snprintf(lbl, sizeof(lbl), "file gpu=%d %dx d%d %s", (int)use_gpu, cdim, dir, fname);
            struct gkyl_rect_grid g_mp, g_1r;
            struct gkyl_array *arr_mp = gkyl_grid_array_new_from_file(&g_mp, f_mp);
            struct gkyl_array *arr_1r = gkyl_grid_array_new_from_file(&g_1r, f_1r);
            check_arrays_eq(arr_1r, arr_mp, 0, false, lbl);
            gkyl_array_release(arr_mp);
            gkyl_array_release(arr_1r);
          }
        }
        gkyl_gyrokinetic_app_release(app_1r);
      }
      gkyl_free(inp1);
      gkyl_comm_release(comm1);
      gkyl_rect_decomp_release(decomp1);
      unlink_prefix_gkyl(name_1r);
    }

    mpi_barrier_world();
    // 3. Read back via GKYL_GEOMETRY_FROMFILE and verify local_ext bit-for-bit.
    inp_ff = gkyl_calloc(1, sizeof(*inp_ff));
    *inp_ff = *inp;
    inp_ff->geometry.geometry_id = GKYL_GEOMETRY_FROMFILE;
    inp_ff->geometry.mapc2p = 0;
    inp_ff->geometry.bfield_func = 0;
    snprintf(inp_ff->geometry.geometry_path, sizeof(inp_ff->geometry.geometry_path), "./");

    app_ff = gkyl_gyrokinetic_app_new(inp_ff);
    if (TEST_CHECK(app_ff != 0)) {
      for (int dir = 0; dir < cdim; ++dir) {
        for (int iq = 0; iq < num_surf_fields; ++iq) {
          const struct gkyl_array *ref =
            surf_field_get(&app_ref->gk_geom->geo_surf[dir], surf_fields[iq].off);
          const struct gkyl_array *act =
            surf_field_get(&app_ff->gk_geom->geo_surf[dir], surf_fields[iq].off);
          char lbl[128];
          snprintf(
            lbl, sizeof(lbl), "read gpu=%d %dx d%d %s", (int)use_gpu, cdim, dir,
            surf_fields[iq].name
          );
          check_arrays_eq(ref, act, &app_ref->local_ext, use_gpu, lbl);
        }
      }
    }
  }

  mpi_barrier_world();
  if (rank == 0) {
    unlink_prefix_gkyl(name_mp);
  }
  mpi_barrier_world();
  if (app_ff) {
    gkyl_gyrokinetic_app_release(app_ff);
  }
  if (app_ref) {
    gkyl_gyrokinetic_app_release(app_ref);
  }
  gkyl_free(inp_ff);
  gkyl_free(inp);
  gkyl_comm_release(comm);
  gkyl_rect_decomp_release(decomp);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
  }
#endif
}

static void
test_gk_geometry_surf_io_1x_ho(void)
{
  run_surf_io_test(1, false);
}
static void
test_gk_geometry_surf_io_2x_ho(void)
{
  run_surf_io_test(2, false);
}
static void
test_gk_geometry_surf_io_3x_ho(void)
{
  run_surf_io_test(3, false);
}
#ifdef GKYL_HAVE_CUDA
static void
test_gk_geometry_surf_io_3x_dev(void)
{
  run_surf_io_test(3, true);
}
#endif

TEST_LIST = {
  {"gk_geometry_surf_io_1x_ho", test_gk_geometry_surf_io_1x_ho},
  {"gk_geometry_surf_io_2x_ho", test_gk_geometry_surf_io_2x_ho},
  {"gk_geometry_surf_io_3x_ho", test_gk_geometry_surf_io_3x_ho},
#ifdef GKYL_HAVE_CUDA
  {"gk_geometry_surf_io_3x_dev", test_gk_geometry_surf_io_3x_dev},
#endif
  {NULL, NULL}
};
