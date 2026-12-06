#include <gkyl_fem_poisson.h>
#include <gkyl_fem_poisson_priv.h>
#include <gkyl_array_reduce.h>
#include <limits.h>

static void
fem_poisson_eval_local_lhs(
  lhsstencil_t ker, const double *eps_p, const double *kSq_p, const double *dx,
  const double *bcvals, int nb, double M[8][8]
)
{
  long loc_idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int i = 0; i < nb; ++i) {
    for (int j = 0; j < nb; ++j) {
      M[i][j] = 0.0;
    }
  }
  struct gkyl_mat_triples *lt = gkyl_mat_triples_new(nb, nb);
  ker(eps_p, kSq_p, dx, bcvals, loc_idx, lt);
  struct gkyl_mat_triples_iter *it = gkyl_mat_triples_iter_new(lt);
  while (gkyl_mat_triples_iter_next(it)) {
    struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(it);
    M[mt.row][mt.col] = mt.val;
  }
  gkyl_mat_triples_iter_release(it);
  gkyl_mat_triples_release(lt);
}

static void
fem_poisson_lhs_assemble_singleton_cell(
  const struct gkyl_fem_poisson *up, const double *eps_p, const double *kSq_p, const int *idx1,
  struct gkyl_mat_triples *tri
)
{
  const int nb = up->num_basis;
  assert(nb <= 8);
  double A_in[8][8], A_tot[8][8], A_f[8][8];
  bool pinned[8] = {false};

  fem_poisson_eval_local_lhs(up->kernels->lhsker[0], eps_p, kSq_p, up->dx, up->bcvals, nb, A_in);
  for (int i = 0; i < nb; ++i) {
    for (int j = 0; j < nb; ++j) {
      A_tot[i][j] = A_in[i][j];
    }
  }

  for (int d = 0; d < up->ndim; ++d) {
    if (up->isdirperiodic[d]) {
      continue;
    }
    for (int side = 0; side < 2; ++side) {
      bool active = (side == 0) ? (idx1[d] == 1) : (idx1[d] == up->num_cells[d]);
      if (!active) {
        continue;
      }
      enum gkyl_poisson_bc_type bc = (side == 0) ? up->bc_lo[d] : up->bc_up[d];
      if (fem_poisson_bc_is_dirichlet(bc)) {
        for (int i = 0; i < nb; ++i) {
          if (fem_poisson_node_on_face(up->ndim, up->poly_order, i, d, side)) {
            pinned[i] = true;
          }
        }
      } else {
        int kf = fem_poisson_single_face_keri(d, side);
        fem_poisson_eval_local_lhs(
          up->kernels->lhsker[kf], eps_p, kSq_p, up->dx, up->bcvals, nb, A_f
        );
        for (int i = 0; i < nb; ++i) {
          for (int j = 0; j < nb; ++j) {
            A_tot[i][j] += (A_f[i][j] - A_in[i][j]);
          }
        }
      }
    }
  }

  for (int i = 0; i < nb; ++i) {
    if (pinned[i]) {
      for (int j = 0; j < nb; ++j) {
        gkyl_mat_triples_insert(tri, up->globalidx[i], up->globalidx[j], 0.0);
      }
      gkyl_mat_triples_insert(tri, up->globalidx[i], up->globalidx[i], 1.0);
    } else {
      for (int j = 0; j < nb; ++j) {
        gkyl_mat_triples_accum(tri, up->globalidx[i], up->globalidx[j], A_tot[i][j]);
      }
    }
  }
}

static void
fem_poisson_rhs_assemble_singleton_cell(
  const struct gkyl_fem_poisson *up, const double *eps_p, const double *rhsin_p,
  const double *phibc_p, const int *idx1, double *brhs_p
)
{
  const int nb = up->num_basis;
  assert(nb <= 8);
  long loc_idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  double b_in[8] = {0.0};
  double b_tot[8] = {0.0};
  bool pinned[8] = {false};

  up->kernels->srcker[0](eps_p, up->dx, rhsin_p, up->bcvals, phibc_p, loc_idx, b_in);
  for (int i = 0; i < nb; ++i) {
    b_tot[i] = b_in[i];
  }

  // Pass 1: accumulate additive non-Dirichlet (Neumann/Robin) face deltas.
  for (int d = 0; d < up->ndim; ++d) {
    if (up->isdirperiodic[d]) {
      continue;
    }
    for (int side = 0; side < 2; ++side) {
      bool active = (side == 0) ? (idx1[d] == 1) : (idx1[d] == up->num_cells[d]);
      if (!active) {
        continue;
      }
      enum gkyl_poisson_bc_type bc = (side == 0) ? up->bc_lo[d] : up->bc_up[d];
      if (!fem_poisson_bc_is_dirichlet(bc)) {
        double b_f[8] = {0.0};
        int kf = fem_poisson_single_face_keri(d, side);
        up->kernels->srcker[kf](eps_p, up->dx, rhsin_p, up->bcvals, phibc_p, loc_idx, b_f);
        for (int i = 0; i < nb; ++i) {
          b_tot[i] += (b_f[i] - b_in[i]);
        }
      }
    }
  }

  // Pass 2: apply Dirichlet / Dirichlet-varying face overwrites in stock
  // dimension precedence (higher dimension overrides lower at corners).
  for (int d = 0; d < up->ndim; ++d) {
    if (up->isdirperiodic[d]) {
      continue;
    }
    for (int side = 0; side < 2; ++side) {
      bool active = (side == 0) ? (idx1[d] == 1) : (idx1[d] == up->num_cells[d]);
      if (!active) {
        continue;
      }
      enum gkyl_poisson_bc_type bc = (side == 0) ? up->bc_lo[d] : up->bc_up[d];
      if (fem_poisson_bc_is_dirichlet(bc)) {
        double b_f[8] = {0.0};
        int kf = fem_poisson_single_face_keri(d, side);
        up->kernels->srcker[kf](eps_p, up->dx, rhsin_p, up->bcvals, phibc_p, loc_idx, b_f);
        for (int i = 0; i < nb; ++i) {
          if (fem_poisson_node_on_face(up->ndim, up->poly_order, i, d, side)) {
            b_tot[i] = b_f[i];
            pinned[i] = true;
          }
        }
      }
    }
  }

  for (int i = 0; i < nb; ++i) {
    if (pinned[i]) {
      brhs_p[up->globalidx[i]] = b_tot[i];
    } else {
      brhs_p[up->globalidx[i]] += b_tot[i];
    }
  }
}

static void
fem_poisson_bias_src_disabled(gkyl_fem_poisson *up, struct gkyl_array *rhsin)
{
}

static void
fem_poisson_bias_src_enabled(gkyl_fem_poisson *up, struct gkyl_array *rhsin)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    assert(gkyl_array_is_cu_dev(rhsin));

    gkyl_fem_poisson_bias_src_enabled_cu(up, rhsin);
    return;
  }
#endif

  gkyl_range_iter_init(&up->solve_iter, up->solve_range);
  int idx0[GKYL_MAX_CDIM], idx1[GKYL_MAX_CDIM];
  double *brhs_p = gkyl_array_fetch(up->brhs, 0);
  while (gkyl_range_iter_next(&up->solve_iter)) {
    long linidx = gkyl_range_idx(up->solve_range, up->solve_iter.idx);

    for (size_t d = 0; d < up->ndim; d++) {
      idx0[d] = up->solve_iter.idx[d] - up->solve_range->lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(up->ndim, up->num_cells, idx1);
    up->kernels->l2g[keri](up->num_cells, idx0, up->globalidx);

    for (int i = 0; i < up->num_bias_plane; i++) {
      // Index of the cell that abuts the plane from below.
      struct gkyl_poisson_bias_plane *bp = &up->bias_planes[i];
      double dx = up->grid.dx[bp->dir];
      int bp_idx_m = (bp->loc - 1e-3 * dx - up->grid.lower[bp->dir]) / dx + 1;

      if (up->solve_iter.idx[bp->dir] == bp_idx_m || up->solve_iter.idx[bp->dir] == bp_idx_m + 1) {
        up->kernels->bias_src_ker[keri](
          -1 + 2 * ((bp_idx_m + 1) - up->solve_iter.idx[bp->dir]), bp->dir, bp->val, up->globalidx,
          brhs_p
        );
      }
    }
  }
}

struct gkyl_fem_poisson *
gkyl_fem_poisson_new(
  const struct gkyl_range *solve_range, const struct gkyl_rect_grid *grid,
  const struct gkyl_basis basis_in, struct gkyl_poisson_bc *bcs,
  struct gkyl_poisson_bias_plane_list *bias_planes, struct gkyl_array *epsilon,
  struct gkyl_array *kSq, bool is_epsilon_const, bool use_gpu
)
{
  // In 1x, and at p=1 in any dimension, the tensor and serendipity bases are
  // identical, so the serendipity kernels are used for a tensor basis there.
  struct gkyl_basis basis = basis_in;
  if (basis.b_type == GKYL_BASIS_MODAL_TENSOR && (basis.ndim == 1 || basis.poly_order == 1)) {
    gkyl_cart_modal_serendip(&basis, basis.ndim, basis.poly_order);
  }

  struct gkyl_fem_poisson *up = gkyl_malloc(sizeof(struct gkyl_fem_poisson));

  up->kernels = gkyl_malloc(sizeof(struct gkyl_fem_poisson_kernels));
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    up->kernels_cu = gkyl_cu_malloc(sizeof(struct gkyl_fem_poisson_kernels));
  } else {
    up->kernels_cu = up->kernels;
  }
#else
  up->kernels_cu = up->kernels;
#endif

  up->solve_range = solve_range;
  up->ndim = grid->ndim;
  up->grid = *grid;
  up->num_basis = basis.num_basis;
  up->basis_type = basis.b_type;
  up->poly_order = basis.poly_order;
  up->basis = basis;
  up->use_gpu = use_gpu;

  // Factor accounting for normalization when subtracting a constant from a
  // DG field and the 1/N to properly compute the volume averaged RHS.
  up->mavgfac = -pow(sqrt(2.), up->ndim) / up->solve_range->volume;

  if (!is_epsilon_const) {
    up->isvareps = true;
    up->epsilon = epsilon;
  } else {
    up->isvareps = false;
    // Create a small gkyl_array to hold the constant epsilon value.
    double *eps_avg = gkyl_malloc(sizeof(double));
#ifdef GKYL_HAVE_CUDA
    up->epsilon = up->use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, 1) :
                                gkyl_array_new(GKYL_DOUBLE, 1, 1);
    struct gkyl_array *eps_cellavg = up->use_gpu ?
                                       gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, epsilon->size) :
                                       gkyl_array_new(GKYL_DOUBLE, 1, epsilon->size);
    gkyl_dg_calc_average_range(&up->basis, 0, eps_cellavg, 0, epsilon, *up->solve_range);
    if (up->use_gpu) {
      double *eps_avg_cu = gkyl_cu_malloc(sizeof(double));
      gkyl_array_reduce_range(eps_avg_cu, eps_cellavg, GKYL_SUM, up->solve_range);
      gkyl_cu_memcpy(eps_avg, eps_avg_cu, sizeof(double), GKYL_CU_MEMCPY_D2H);
      gkyl_cu_free(eps_avg_cu);
    } else {
      gkyl_array_reduce_range(eps_avg, eps_cellavg, GKYL_SUM, up->solve_range);
    }
#else
    up->epsilon = gkyl_array_new(GKYL_DOUBLE, 1, 1);
    struct gkyl_array *eps_cellavg = gkyl_array_new(GKYL_DOUBLE, 1, epsilon->size);

    gkyl_dg_calc_average_range(&up->basis, 0, eps_cellavg, 0, epsilon, *up->solve_range);
    gkyl_array_reduce_range(eps_avg, eps_cellavg, GKYL_SUM, up->solve_range);
#endif
    gkyl_array_shiftc(up->epsilon, eps_avg[0] / up->solve_range->volume, 0);
    gkyl_array_release(eps_cellavg);
    gkyl_free(eps_avg);
  }

  // We assume epsilon and kSq live on the device, and we create a host-side
  // copies temporarily to compute the LHS matrix. This also works for CPU solves.
  struct gkyl_array *epsilon_ho =
    gkyl_array_new(GKYL_DOUBLE, up->epsilon->ncomp, up->epsilon->size);
  gkyl_array_copy(epsilon_ho, up->epsilon);
  struct gkyl_array *kSq_ho;
  if (kSq) {
    up->ishelmholtz = true;
    kSq_ho = gkyl_array_new(GKYL_DOUBLE, kSq->ncomp, kSq->size);
    gkyl_array_copy(kSq_ho, kSq);
  } else {
    up->ishelmholtz = false;
    kSq_ho = gkyl_array_new(GKYL_DOUBLE, up->num_basis, 1);
    gkyl_array_clear(kSq_ho, 0.);
  }

  up->globalidx =
    gkyl_malloc(sizeof(long[up->num_basis])); // global index, one for each basis in a cell.

  for (int d = 0; d < up->ndim; d++) {
    up->num_cells[d] = up->solve_range->upper[d] - up->solve_range->lower[d] + 1;
  }

  // Prepare for periodic domain case.
  for (int d = 0; d < up->ndim; d++) {
    // Sanity check.
    if ((bcs->lo_type[d] == GKYL_POISSON_PERIODIC && bcs->up_type[d] != GKYL_POISSON_PERIODIC) ||
        (bcs->lo_type[d] != GKYL_POISSON_PERIODIC && bcs->up_type[d] == GKYL_POISSON_PERIODIC)) {
      assert(false);
    }
  }
  up->has_singleton_nonper = false;
  for (int d = 0; d < up->ndim; d++) {
    up->isdirperiodic[d] = bcs->lo_type[d] == GKYL_POISSON_PERIODIC;
    up->bc_lo[d] = bcs->lo_type[d];
    up->bc_up[d] = bcs->up_type[d];
    if (!up->isdirperiodic[d] && up->num_cells[d] == 1) {
      up->has_singleton_nonper = true;
    }
  }
  up->isdomperiodic = true;
  for (int d = 0; d < up->ndim; d++) {
    up->isdomperiodic = up->isdomperiodic && up->isdirperiodic[d];
  }
  if (up->isdomperiodic) {
#ifdef GKYL_HAVE_CUDA
    if (up->use_gpu) {
      up->rhs_cellavg = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, epsilon->size);
      up->rhs_avg_cu = (double *)gkyl_cu_malloc(sizeof(double));
    } else {
      up->rhs_cellavg = gkyl_array_new(GKYL_DOUBLE, 1, epsilon->size);
    }
#else
    up->rhs_cellavg = gkyl_array_new(GKYL_DOUBLE, 1, epsilon->size);
#endif
    up->rhs_avg = (double *)gkyl_malloc(sizeof(double));
    gkyl_array_clear(up->rhs_cellavg, 0.0);
  }

  // Pack BC values into a single array for easier use in kernels.
  for (int d = 0; d < up->ndim; d++) {
    for (int k = 0; k < 6; k++) {
      up->bcvals[d * 2 * 3 + k] = 0.0; // default. Not used in some cases (e.g. periodic).
    }
    if (bcs->lo_type[d] != GKYL_POISSON_PERIODIC) {
      int vnum, voff;
      vnum = bcs->lo_type[d] == GKYL_POISSON_ROBIN ? 3 : 1;
      voff = bcs->lo_type[d] == GKYL_POISSON_ROBIN ? 0 : 2;
      for (int k = 0; k < vnum; k++) {
        up->bcvals[d * 2 * 3 + voff + k] = bcs->lo_value[d].v[k];
      }

      vnum = bcs->up_type[d] == GKYL_POISSON_ROBIN ? 3 : 1;
      voff = bcs->up_type[d] == GKYL_POISSON_ROBIN ? 0 : 2;
      for (int k = 0; k < vnum; k++) {
        up->bcvals[d * 2 * 3 + voff + 3 + k] = bcs->up_value[d].v[k];
      }
    }
  }
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    up->bcvals_cu = (double *)gkyl_cu_malloc(sizeof(double[GKYL_MAX_CDIM * 3 * 2]));
    gkyl_cu_memcpy(
      up->bcvals_cu, up->bcvals, sizeof(double[GKYL_MAX_CDIM * 3 * 2]), GKYL_CU_MEMCPY_H2D
    );
  }
#endif

  // Check if one of the boundaries needs a spatially varying Dirichlet BC.
  up->isdirichletvar = false;
  for (int d = 0; d < up->ndim; d++) {
    up->isdirichletvar = up->isdirichletvar || (bcs->lo_type[d] == GKYL_POISSON_DIRICHLET_VARYING ||
                                                bcs->up_type[d] == GKYL_POISSON_DIRICHLET_VARYING);
  }

  // Compute the number of local and global nodes.
  up->numnodes_local = up->num_basis;
  up->numnodes_global = gkyl_fem_poisson_global_num_nodes(
    up->ndim, up->poly_order, basis.b_type, up->num_cells, up->isdirperiodic
  );

  for (int d = 0; d < up->ndim; d++) {
    up->dx[d] = up->grid.dx[d]; // Cell lengths.
  }
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    up->dx_cu = (double *)gkyl_cu_malloc(sizeof(double[GKYL_MAX_CDIM]));
    gkyl_cu_memcpy(up->dx_cu, up->dx, sizeof(double[GKYL_MAX_CDIM]), GKYL_CU_MEMCPY_H2D);
  }
#endif

  up->brhs = gkyl_array_new(GKYL_DOUBLE, 1, up->numnodes_global); // Global right side vector.

  // Select local-to-global mapping kernels:
  fem_poisson_choose_local2global_kernels(&basis, up->isdirperiodic, up->kernels->l2g);

  // Select lhs kernels:
  fem_poisson_choose_lhs_kernels(&basis, bcs, up->isvareps, up->kernels->lhsker);

  // Select rhs src kernels:
  fem_poisson_choose_src_kernels(&basis, bcs, up->isvareps, up->kernels->srcker);

  // Select sol kernel:
  up->kernels->solker = fem_poisson_choose_sol_kernels(&basis);

  // Copy the biasing plane list (bias_planes) to the Poisson updater
  up->num_bias_plane = 0;
  if (bias_planes) {
    if (bias_planes->num_bias_plane > 0) {
      // Select biasing kernels:
      fem_poisson_choose_bias_lhs_kernels(&basis, up->isdirperiodic, up->kernels->bias_lhs_ker);
      fem_poisson_choose_bias_src_kernels(&basis, up->isdirperiodic, up->kernels->bias_src_ker);
      // Copy biased planes' info into updater.
      up->num_bias_plane = bias_planes->num_bias_plane;
      size_t bp_sz = bias_planes->num_bias_plane * sizeof(struct gkyl_poisson_bias_plane);
      if (up->use_gpu) {
        up->bias_planes =
          gkyl_cu_malloc(bias_planes->num_bias_plane * sizeof(struct gkyl_poisson_bias_plane));
        gkyl_cu_memcpy(up->bias_planes, bias_planes->bp, bp_sz, GKYL_CU_MEMCPY_H2D);
      } else {
        up->bias_planes =
          gkyl_malloc(bias_planes->num_bias_plane * sizeof(struct gkyl_poisson_bias_plane));
        memcpy(up->bias_planes, bias_planes->bp, bp_sz);
      }
    }
  }

#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    fem_poisson_choose_kernels_cu(up, bcs);
  }
#endif

  // Create a linear Ax=B problem. Here A is the discrete (global) matrix
  // representation of the LHS of the Helmholtz equation.
  // SuperLU / cuDSS / cuSOLVER backends use 32-bit int dimensions.
  assert(up->numnodes_global > 0 && up->numnodes_global <= INT_MAX);
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    up->prob_cu =
      gkyl_culinsolver_prob_new(1, (int)up->numnodes_global, (int)up->numnodes_global, 1);
  } else {
    up->prob = gkyl_superlu_prob_new(1, (int)up->numnodes_global, (int)up->numnodes_global, 1);
  }
#else
  up->prob = gkyl_superlu_prob_new(1, (int)up->numnodes_global, (int)up->numnodes_global, 1);
#endif

  // Assign non-zero elements in A.
  struct gkyl_mat_triples **tri = gkyl_malloc(sizeof(struct gkyl_mat_triples *));
  tri[0] = gkyl_mat_triples_new(up->numnodes_global, up->numnodes_global);
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_mat_triples_set_rowmaj_order(tri[0]);
  }
#endif
  gkyl_range_iter_init(&up->solve_iter, up->solve_range);
  int idx0[GKYL_MAX_CDIM], idx1[GKYL_MAX_CDIM];
  while (gkyl_range_iter_next(&up->solve_iter)) {
    long linidx = gkyl_range_idx(up->solve_range, up->solve_iter.idx);

    double *eps_p = up->isvareps ? gkyl_array_fetch(epsilon_ho, linidx) :
                                   gkyl_array_fetch(epsilon_ho, 0);
    double *kSq_p = up->ishelmholtz ? gkyl_array_fetch(kSq_ho, linidx) :
                                      gkyl_array_fetch(kSq_ho, 0);

    for (size_t d = 0; d < up->ndim; d++) {
      idx0[d] = up->solve_iter.idx[d] - up->solve_range->lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(up->ndim, up->num_cells, idx1);
    up->kernels->l2g[keri](up->num_cells, idx0, up->globalidx);

    // Apply the -nabla . (epsilon*nabla)-kSq stencil.
    if (up->has_singleton_nonper) {
      fem_poisson_lhs_assemble_singleton_cell(up, eps_p, kSq_p, idx1, tri[0]);
    } else {
      keri = idx_to_inloup_ker(up->ndim, up->num_cells, idx1);
      up->kernels->lhsker[keri](eps_p, kSq_p, up->dx, up->bcvals, up->globalidx, tri[0]);
    }
  }

  if (up->num_bias_plane > 0) {
    // If biased planes are specified, replace the corresponding equation in the
    // linear system so it only has a 1.
    gkyl_range_iter_init(&up->solve_iter, up->solve_range);
    while (gkyl_range_iter_next(&up->solve_iter)) {
      long linidx = gkyl_range_idx(up->solve_range, up->solve_iter.idx);

      for (size_t d = 0; d < up->ndim; d++) {
        idx0[d] = up->solve_iter.idx[d] - up->solve_range->lower[d];
        idx1[d] = idx0[d] + 1;
      }
      int keri = idx_to_inup_ker(up->ndim, up->num_cells, idx1);
      up->kernels->l2g[keri](up->num_cells, idx0, up->globalidx);

      for (int i = 0; i < bias_planes->num_bias_plane; i++) {
        // Index of the cell that abuts the plane from below.
        struct gkyl_poisson_bias_plane *bp = &bias_planes->bp[i];
        double dx = up->grid.dx[bp->dir];
        int bp_idx_m = (bp->loc - 1e-3 * dx - up->grid.lower[bp->dir]) / dx + 1;

        if (up->solve_iter.idx[bp->dir] == bp_idx_m ||
            up->solve_iter.idx[bp->dir] == bp_idx_m + 1) {
          up->kernels->bias_lhs_ker[keri](
            -1 + 2 * ((bp_idx_m + 1) - up->solve_iter.idx[bp->dir]), bp->dir, up->globalidx, tri[0]
          );
        }
      }
    }

    up->bias_plane_src = fem_poisson_bias_src_enabled;
  } else {
    up->bias_plane_src = fem_poisson_bias_src_disabled;
  }

  // A fully periodic (non-Helmholtz) problem is singular: the potential is only
  // defined up to a constant. A direct factorization of the singular matrix is not
  // reliable (an exactly zero pivot leaves the solve undone), so fix the gauge by
  // replacing the equation of global node 0 with phi_0 = 0 (its right side is zeroed
  // in set_rhs). The constant is removed again after the solve, so the returned
  // zero-mean potential is unchanged. A bias plane already fixes the potential (the
  // system is not singular), so a biased problem keeps its prescribed values.
  up->pin_gauge = up->isdomperiodic && !(up->ishelmholtz) && up->num_bias_plane == 0;
  if (up->pin_gauge) {
    long ncol = 0;
    long *cols = gkyl_malloc(sizeof(long) * gkyl_mat_triples_size(tri[0]));
    struct gkyl_mat_triples_iter *it = gkyl_mat_triples_iter_new(tri[0]);
    while (gkyl_mat_triples_iter_next(it)) {
      struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(it);
      if (mt.row == 0) {
        cols[ncol++] = mt.col;
      }
    }
    gkyl_mat_triples_iter_release(it);
    for (long k = 0; k < ncol; ++k) {
      gkyl_mat_triples_insert(tri[0], 0, cols[k], 0.0);
    }
    gkyl_mat_triples_insert(tri[0], 0, 0, 1.0);
    gkyl_free(cols);
  }

#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_culinsolver_amat_from_triples(up->prob_cu, tri);
  } else {
    gkyl_superlu_amat_from_triples(up->prob, tri);
  }
#else
  gkyl_superlu_amat_from_triples(up->prob, tri);
#endif

  gkyl_mat_triples_release(tri[0]);
  gkyl_free(tri);
  gkyl_array_release(epsilon_ho);
  gkyl_array_release(kSq_ho);

  return up;
}

void
gkyl_fem_poisson_set_use_superlu_system_memory(gkyl_fem_poisson *up)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    return;
  }
#endif
  gkyl_superlu_prob_set_use_system_memory(up->prob);
}

// Subtract the volume average of the first DG field in arr from arr.
static void
fem_poisson_subtract_vol_avg(gkyl_fem_poisson *up, struct gkyl_array *arr)
{
  gkyl_array_clear(up->rhs_cellavg, 0.0);
  gkyl_dg_calc_average_range(&up->basis, 0, up->rhs_cellavg, 0, arr, *up->solve_range);
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_array_reduce_range(up->rhs_avg_cu, up->rhs_cellavg, GKYL_SUM, up->solve_range);
    gkyl_cu_memcpy(up->rhs_avg, up->rhs_avg_cu, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(up->rhs_avg, up->rhs_cellavg, GKYL_SUM, up->solve_range);
  }
#else
  gkyl_array_reduce_range(up->rhs_avg, up->rhs_cellavg, GKYL_SUM, up->solve_range);
#endif
  gkyl_array_shiftc(arr, up->mavgfac * up->rhs_avg[0], 0);
}

void
gkyl_fem_poisson_set_rhs(
  gkyl_fem_poisson *up, struct gkyl_array *rhsin, const struct gkyl_array *phibc
)
{
  if (up->isdomperiodic && !(up->ishelmholtz)) {
    // Subtract the volume averaged RHS from the RHS.
    fem_poisson_subtract_vol_avg(up, rhsin);
  }

#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    assert(gkyl_array_is_cu_dev(rhsin));
    if (phibc) {
      assert(gkyl_array_is_cu_dev(phibc));
    }

    gkyl_fem_poisson_set_rhs_cu(up, rhsin, phibc);
    return;
  }
#endif

  gkyl_array_clear(up->brhs, 0.0);

  gkyl_range_iter_init(&up->solve_iter, up->solve_range);
  int idx0[GKYL_MAX_CDIM], idx1[GKYL_MAX_CDIM];
  double *brhs_p = gkyl_array_fetch(up->brhs, 0);
  while (gkyl_range_iter_next(&up->solve_iter)) {
    long linidx = gkyl_range_idx(up->solve_range, up->solve_iter.idx);

    double *eps_p = up->isvareps ? gkyl_array_fetch(up->epsilon, linidx) :
                                   gkyl_array_fetch(up->epsilon, 0);
    double *rhsin_p = gkyl_array_fetch(rhsin, linidx);
    const double *phibc_p = up->isdirichletvar ? gkyl_array_cfetch(phibc, linidx) : NULL;

    for (size_t d = 0; d < up->ndim; d++) {
      idx0[d] = up->solve_iter.idx[d] - up->solve_range->lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(up->ndim, up->num_cells, idx1);
    up->kernels->l2g[keri](up->num_cells, idx0, up->globalidx);

    // Apply the RHS source stencil. It's mostly the mass matrix times a
    // modal-to-nodal operator times the source, modified by BCs in skin cells.
    if (up->has_singleton_nonper) {
      fem_poisson_rhs_assemble_singleton_cell(up, eps_p, rhsin_p, phibc_p, idx1, brhs_p);
    } else {
      keri = idx_to_inloup_ker(up->ndim, up->num_cells, idx1);
      up->kernels->srcker[keri](eps_p, up->dx, rhsin_p, up->bcvals, phibc_p, up->globalidx, brhs_p);
    }
  }
  if (up->pin_gauge) {
    brhs_p[0] = 0.0; // gauge equation phi_0 = 0 (see the matrix assembly).
  }

  // Set the corresponding entries to the biasing potential.
  up->bias_plane_src(up, rhsin);

  gkyl_superlu_brhs_from_array(up->prob, brhs_p);
}

void
gkyl_fem_poisson_solve(gkyl_fem_poisson *up, struct gkyl_array *phiout)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    assert(gkyl_array_is_cu_dev(phiout));
    gkyl_fem_poisson_solve_cu(up, phiout);
    if (up->pin_gauge) {
      fem_poisson_subtract_vol_avg(up, phiout);
    }
    return;
  }
#endif

  gkyl_superlu_solve(up->prob);

  gkyl_array_clear(phiout, 0.0);

  int idx0[GKYL_MAX_CDIM], idx1[GKYL_MAX_CDIM];
  gkyl_range_iter_init(&up->solve_iter, up->solve_range);
  while (gkyl_range_iter_next(&up->solve_iter)) {
    long linidx = gkyl_range_idx(up->solve_range, up->solve_iter.idx);

    double *phiout_p = gkyl_array_fetch(phiout, linidx);

    for (size_t d = 0; d < up->ndim; d++) {
      idx0[d] = up->solve_iter.idx[d] - up->solve_range->lower[d];
      idx1[d] = idx0[d] + 1;
    }
    int keri = idx_to_inup_ker(up->ndim, up->num_cells, idx1);
    up->kernels->l2g[keri](up->num_cells, idx0, up->globalidx);

    up->kernels->solker(gkyl_superlu_get_rhs_ptr(up->prob, 0), up->globalidx, phiout_p);
  }

  // In a fully periodic (non-Helmholtz) problem the potential is only defined up
  // to a constant, and the constant returned by the direct solve of the singular
  // system is arbitrary. Fix the gauge by removing the volume average of phi.
  if (up->pin_gauge) {
    fem_poisson_subtract_vol_avg(up, phiout);
  }
}

void
gkyl_fem_poisson_release(gkyl_fem_poisson *up)
{
  if (up->isdomperiodic) {
    gkyl_array_release(up->rhs_cellavg);
    gkyl_free(up->rhs_avg);
  }

  if (!up->isvareps) {
    gkyl_array_release(up->epsilon);
  }

#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_cu_free(up->kernels_cu);
    gkyl_cu_free(up->dx_cu);
    if (up->isdomperiodic) {
      gkyl_cu_free(up->rhs_avg_cu);
    }
    gkyl_cu_free(up->bcvals_cu);
    gkyl_culinsolver_prob_release(up->prob_cu);

    if (up->num_bias_plane > 0) {
      gkyl_cu_free(up->bias_planes);
    }
  } else {
    gkyl_superlu_prob_release(up->prob);

    if (up->num_bias_plane > 0) {
      gkyl_free(up->bias_planes);
    }
  }
#else
  gkyl_superlu_prob_release(up->prob);
  if (up->num_bias_plane > 0) {
    gkyl_free(up->bias_planes);
  }
#endif

  gkyl_free(up->globalidx);
  gkyl_array_release(up->brhs);
  gkyl_free(up->kernels);
  gkyl_free(up);
}
