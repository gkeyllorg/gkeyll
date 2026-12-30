#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_binormal_shift.h>
#include <gkyl_binormal_shift_priv.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_twistshift_dg.h>
#include <gkyl_util.h>

#include <assert.h>
#include <string.h>

// Default number of Gauss nodes per cell along par_dir.
#define BINORMAL_SHIFT_DEFAULT_NUM_QUAD 4

// Context to evaluate the user shift S(x,z) at a fixed par_dir coordinate.
struct bs_shift_at_z_ctx {
  evalf_t shift_func;
  void *shift_func_ctx;
  double par_coord;
};

static void
bs_shift_at_z(double t, const double *xn, double *fout, void *ctx)
{
  struct bs_shift_at_z_ctx *sctx = ctx;
  double xz[] = {xn[0], sctx->par_coord};
  sctx->shift_func(t, xz, fout, sctx->shift_func_ctx);
}

static void
bs_cell_matvec_ho(
  int num_basis, const double *mat, double beta, const struct gkyl_array *in,
  struct gkyl_array *out, const struct gkyl_range *range
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *in_c = gkyl_array_cfetch(in, loc);
    double *out_c = gkyl_array_fetch(out, loc);
    for (int l = 0; l < num_basis; ++l) {
      double sum = 0.0;
      for (int m = 0; m < num_basis; ++m) {
        sum += mat[l * num_basis + m] * in_c[m];
      }
      out_c[l] = beta * out_c[l] + sum;
    }
  }
}

// Compute the embedding and projection matrices for each Gauss node xi_q in
// par_dir (logical coordinates in [-1,1]^3, orthonormal basis):
//   embed[q][m][n] = int psi_m(x,y,z) psi_n(x,y,xi_q) dx dy dz,
//   proj[q][l][m] = w_q int psi_l(x,y,xi_q) psi_m(x,y,0) dx dy.
// embed gives the par_dir-independent field equal to fin(x,y,xi_q), and
// sum_q proj[q].shifted slice q is the Gauss quadrature of the par_dir projection.
static void
bs_calc_mats(
  const struct gkyl_basis *basis, int par_dir, int num_quad, const double *ord_par,
  const double *wgt_par, double *embed_ho, double *proj_ho
)
{
  const int ndim = basis->ndim, nb = basis->num_basis;
  const int nq_perp = basis->poly_order + 1; // Exact for products of two basis functions.
  double ord_perp[nq_perp], wgt_perp[nq_perp];
  gkyl_gauleg(-1.0, 1.0, ord_perp, wgt_perp, nq_perp);

  // The two directions perpendicular to par_dir.
  int perp[2], ic = 0;
  for (int d = 0; d < ndim; ++d) {
    if (d != par_dir) {
      perp[ic++] = d;
    }
  }

  double psi_a[nb], psi_b[nb];
  for (int q = 0; q < num_quad; ++q) {
    double *embed = &embed_ho[q * nb * nb];
    double *proj = &proj_ho[q * nb * nb];
    for (int k = 0; k < nb * nb; ++k) {
      embed[k] = proj[k] = 0.0;
    }

    for (int i = 0; i < nq_perp; ++i) {
      for (int j = 0; j < nq_perp; ++j) {
        double w_ij = wgt_perp[i] * wgt_perp[j];
        double xi[GKYL_MAX_DIM];
        xi[perp[0]] = ord_perp[i];
        xi[perp[1]] = ord_perp[j];

        // Basis at the node (xi_i, xi_j, xi_q).
        xi[par_dir] = ord_par[q];
        basis->eval(xi, psi_b);

        // Projection matrix: psi_l at xi_q against par_dir-independent psi_m.
        xi[par_dir] = 0.0;
        basis->eval(xi, psi_a);
        for (int l = 0; l < nb; ++l) {
          for (int m = 0; m < nb; ++m) {
            proj[l * nb + m] += wgt_par[q] * w_ij * psi_b[l] * psi_a[m];
          }
        }

        // Embedding matrix: integrate psi_m over par_dir against fin(xi_q).
        for (int c = 0; c < nq_perp; ++c) {
          xi[par_dir] = ord_perp[c];
          basis->eval(xi, psi_a);
          for (int m = 0; m < nb; ++m) {
            for (int n = 0; n < nb; ++n) {
              embed[m * nb + n] += w_ij * wgt_perp[c] * psi_a[m] * psi_b[n];
            }
          }
        }
      }
    }
  }
}

// Apply the shift by twist-shifting slices at the par_dir Gauss nodes and
// projecting them back onto the par_dir basis (host only, used to build the
// composed blocks).
static void
bs_apply_nodal_ho(
  int nb, int nq, int num_planes, const double *embed, const double *proj,
  struct gkyl_twistshift_dg **ts, struct gkyl_array *buffer, const struct gkyl_array *fin,
  struct gkyl_array *fout, const struct gkyl_range *local
)
{
  gkyl_array_clear_range(fout, 0.0, local);
  for (int q = 0; q < nq; ++q) {
    // Slice at node q as a par_dir-independent field.
    bs_cell_matvec_ho(nb, &embed[q * nb * nb], 0.0, fin, buffer, local);
    // Shift each plane by S(x, z_q).
    for (int k = 0; k < num_planes; ++k) {
      gkyl_twistshift_dg_advance(ts[k * nq + q], buffer, buffer);
    }
    // Add the slice's contribution to the par_dir projection.
    bs_cell_matvec_ho(nb, &proj[q * nb * nb], 1.0, buffer, fout, local);
  }
}

struct gkyl_binormal_shift *
gkyl_binormal_shift_inew(const struct gkyl_binormal_shift_inp *inp)
{
  const int ndim = inp->grid->ndim;
  assert(ndim == 3 && inp->basis->ndim == 3);
  assert(inp->basis->poly_order == 1);
  assert(inp->basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY);
  assert(
    inp->shift_dir != inp->shear_dir && inp->shift_dir != inp->par_dir &&
    inp->shear_dir != inp->par_dir
  );
  // The twist-shift kernels need the whole periodic shift_dir and shear_dir
  // extents in the local range.
  assert(
    inp->local->lower[inp->shift_dir] == 1 &&
    inp->local->upper[inp->shift_dir] == inp->grid->cells[inp->shift_dir]
  );
  assert(
    inp->local->lower[inp->shear_dir] == 1 &&
    inp->local->upper[inp->shear_dir] == inp->grid->cells[inp->shear_dir]
  );

  struct gkyl_binormal_shift *up = gkyl_malloc(sizeof(*up));
  up->num_basis = inp->basis->num_basis;
  up->shift_dir = inp->shift_dir;
  up->shear_dir = inp->shear_dir;
  up->par_dir = inp->par_dir;
  up->local = *inp->local;
  up->use_gpu = inp->use_gpu;
  up->num_shift_cells = inp->grid->cells[inp->shift_dir];
  up->num_shear_cells = up->local.upper[inp->shear_dir] - up->local.lower[inp->shear_dir] + 1;

  const int nb = up->num_basis, par_dir = inp->par_dir, sd = inp->shift_dir;
  const int ny = up->num_shift_cells;
  const int nq = inp->num_quad > 0 ? inp->num_quad : BINORMAL_SHIFT_DEFAULT_NUM_QUAD;
  const int num_planes = up->local.upper[par_dir] - up->local.lower[par_dir] + 1;
  const long num_col = (long)up->num_shear_cells * num_planes;

  double ord_par[nq], wgt_par[nq];
  gkyl_gauleg(-1.0, 1.0, ord_par, wgt_par, nq);
  double *embed = gkyl_malloc(nq * nb * nb * sizeof(double));
  double *proj = gkyl_malloc(nq * nb * nb * sizeof(double));
  bs_calc_mats(inp->basis, par_dir, nq, ord_par, wgt_par, embed, proj);

  // One host twist-shift per (par_dir plane, Gauss node). Each acts in place on
  // a single plane, shifting it by S(x, z_q) with z_q the node's coordinate.
  struct gkyl_twistshift_dg **ts = gkyl_malloc(num_planes * nq * sizeof(*ts));
  const int num_ghost[] = {1, 1, 1};
  for (int k = 0; k < num_planes; ++k) {
    int plane_idx = up->local.lower[par_dir] + k;
    int lo[GKYL_MAX_DIM], hi[GKYL_MAX_DIM];
    for (int d = 0; d < ndim; ++d) {
      lo[d] = up->local.lower[d];
      hi[d] = up->local.upper[d];
    }
    lo[par_dir] = hi[par_dir] = plane_idx;
    struct gkyl_range plane_r;
    gkyl_sub_range_init(&plane_r, inp->local_ext, lo, hi);

    double par_center = inp->grid->lower[par_dir] + (plane_idx - 0.5) * inp->grid->dx[par_dir];
    for (int q = 0; q < nq; ++q) {
      struct bs_shift_at_z_ctx sctx = {
        .shift_func = inp->shift_func,
        .shift_func_ctx = inp->shift_func_ctx,
        .par_coord = par_center + 0.5 * inp->grid->dx[par_dir] * ord_par[q],
      };
      // The shift is projected on the shear_dir basis during creation, so
      // sctx only needs to live through this call.
      ts[k * nq + q] = gkyl_twistshift_dg_inew(&(struct gkyl_twistshift_dg_inp){
        .bc_dir = par_dir,
        .shift_dir = sd,
        .shear_dir = inp->shear_dir,
        .edge = GKYL_LOWER_EDGE,
        .cdim = ndim,
        .bcdir_ext_update_r = &plane_r,
        .num_ghost = num_ghost,
        .basis = inp->basis,
        .grid = inp->grid,
        .shift_func = bs_shift_at_z,
        .shift_func_ctx = &sctx,
        .use_gpu = false,
      });
    }
  }

  // Compose the blocks by applying the nodal shift to unit fields: basis m set
  // in the first shift_dir cell of every column. The response in cell j of a
  // column is column m of the block for donor offset o = (y_lo - j) mod Ny.
  const long vol = inp->local_ext->volume;
  struct gkyl_array *buffer = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  struct gkyl_array *unit = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  struct gkyl_array *resp = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  gkyl_array_clear(buffer, 0.0);
  double *dense = gkyl_calloc(num_col * ny * nb * nb, sizeof(double));
  const int ylo = up->local.lower[sd];
  struct gkyl_range_iter iter;
  for (int m = 0; m < nb; ++m) {
    gkyl_array_clear(unit, 0.0);
    gkyl_range_iter_init(&iter, &up->local);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[sd] == ylo) {
        double *u_c = gkyl_array_fetch(unit, gkyl_range_idx(&up->local, iter.idx));
        u_c[m] = 1.0;
      }
    }
    bs_apply_nodal_ho(nb, nq, num_planes, embed, proj, ts, buffer, unit, resp, &up->local);

    gkyl_range_iter_init(&iter, &up->local);
    while (gkyl_range_iter_next(&iter)) {
      const double *r_c = gkyl_array_cfetch(resp, gkyl_range_idx(&up->local, iter.idx));
      long col = (iter.idx[up->shear_dir] - up->local.lower[up->shear_dir]) +
                 (long)up->num_shear_cells * (iter.idx[par_dir] - up->local.lower[par_dir]);
      int o = (ny - (iter.idx[sd] - ylo)) % ny;
      double *blk = &dense[(col * ny + o) * nb * nb];
      for (int l = 0; l < nb; ++l) {
        blk[l * nb + m] = r_c[l];
      }
    }
  }

  // Keep only the offsets with a nonzero block, padded to the same count per column.
  up->num_off = 1;
  for (long c = 0; c < num_col; ++c) {
    int cnt = 0;
    for (int o = 0; o < ny; ++o) {
      const double *blk = &dense[(c * ny + o) * nb * nb];
      for (int e = 0; e < nb * nb; ++e) {
        if (blk[e] != 0.0) {
          cnt += 1;
          break;
        }
      }
    }
    up->num_off = cnt > up->num_off ? cnt : up->num_off;
  }
  const int no = up->num_off;
  int *off_ho = gkyl_calloc(num_col * no, sizeof(int));
  double *mat_ho = gkyl_calloc(num_col * no * nb * nb, sizeof(double));
  for (long c = 0; c < num_col; ++c) {
    int s = 0;
    for (int o = 0; o < ny; ++o) {
      const double *blk = &dense[(c * ny + o) * nb * nb];
      bool nonzero = false;
      for (int e = 0; e < nb * nb; ++e) {
        nonzero = nonzero || blk[e] != 0.0;
      }
      if (nonzero) {
        off_ho[c * no + s] = o;
        memcpy(&mat_ho[(c * no + s) * nb * nb], blk, nb * nb * sizeof(double));
        s += 1;
      }
    }
  }

  if (up->use_gpu) {
    up->off = gkyl_cu_malloc(num_col * no * sizeof(int));
    up->mat = gkyl_cu_malloc(num_col * no * nb * nb * sizeof(double));
    gkyl_cu_memcpy(up->off, off_ho, num_col * no * sizeof(int), GKYL_CU_MEMCPY_H2D);
    gkyl_cu_memcpy(up->mat, mat_ho, num_col * no * nb * nb * sizeof(double), GKYL_CU_MEMCPY_H2D);
    gkyl_free(off_ho);
    gkyl_free(mat_ho);
  } else {
    up->off = off_ho;
    up->mat = mat_ho;
  }

  gkyl_free(dense);
  gkyl_array_release(resp);
  gkyl_array_release(unit);
  gkyl_array_release(buffer);
  for (int i = 0; i < num_planes * nq; ++i) {
    gkyl_twistshift_dg_release(ts[i]);
  }
  gkyl_free(ts);
  gkyl_free(proj);
  gkyl_free(embed);

  return up;
}

void
gkyl_binormal_shift_advance(
  struct gkyl_binormal_shift *up, const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  assert(fin != fout);
  assert(fin->ncomp == fout->ncomp && fin->ncomp % up->num_basis == 0);
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    binormal_shift_advance_cu(up, fin, fout);
    return;
  }
#endif

  const int num_blk = fin->ncomp / up->num_basis;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->local);
  while (gkyl_range_iter_next(&iter)) {
    for (int b = 0; b < num_blk; ++b) {
      binormal_shift_cell(up, fin, fout, iter.idx, b);
    }
  }
}

void
gkyl_binormal_shift_release(struct gkyl_binormal_shift *up)
{
  if (up->use_gpu) {
    gkyl_cu_free(up->off);
    gkyl_cu_free(up->mat);
  } else {
    gkyl_free(up->off);
    gkyl_free(up->mat);
  }
  gkyl_free(up);
}
