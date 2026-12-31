#include <limits.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_vacuum_einstein_der_damp.h>
#include <gkyl_vacuum_einstein_frame.h>

struct gkyl_vacuum_einstein_der_damp {
  int ndim; // Number of dimensions of the grid.
  double dx[GKYL_MAX_CDIM]; // Cell sizes.
  struct gkyl_range range, range_ext; // Update range and the range of the arrays.
  struct gkyl_wave_geom *geom; // Geometry of the grid.
  // First and last cell of the grid at a physical boundary of each direction (no cell of the grid
  // has the index if the edge is not one).
  int phys_lo[GKYL_MAX_CDIM], phys_up[GKYL_MAX_CDIM];
  double excision_threshold; // Excision threshold (lapse).
  double kappa; // Damping rate, in units of the lapse.
};

// Symmetric part of the 3 x 3 matrix mat.
static inline void
der_damp_symmetrise(const double *mat, double sym[3][3])
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      sym[i][j] = 0.5 * (mat[(3 * i) + j] + mat[(3 * j) + i]);
    }
  }
}

// Derivatives d_k gamma_ij of the symmetric part of the metric at the cell idx, of second order:
// the sum over the directions d of the grid of the mean area vector of the two faces of the cell
// in d, over its volume, times the difference along d (centred, or one-sided at a physical
// boundary). Returns false if a cell of the differences is excised.
static bool
der_damp_metric_der(
  const gkyl_vacuum_einstein_der_damp *up, const int *idx, const struct gkyl_array *qarr,
  double metric_der[3][3][3]
)
{
  // Differences of a centred and of a one-sided stencil: offsets of the cells and their weights.
  static const int offsets[2][3] = {{-1, 0, 1}, {0, 1, 2}};
  static const double weights[2][3] = {{-0.5, 0.0, 0.5}, {-1.5, 2.0, -0.5}};

  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        metric_der[k][i][j] = 0.0;
      }
    }
  }

  bool is_live = true;
  const struct gkyl_wave_cell_geom *cg_lo = gkyl_wave_geom_get(up->geom, idx);
  for (int d = 0; d < up->ndim; d++) {
    int idx_s[GKYL_MAX_DIM];
    gkyl_copy_int_arr(up->ndim, idx, idx_s);
    idx_s[d] = idx[d] + 1; // Cell that owns the upper face.
    const struct gkyl_wave_cell_geom *cg_up = gkyl_wave_geom_get(up->geom, idx_s);

    // The one-sided difference runs into the grid.
    int side = idx[d] == up->phys_lo[d] ? 1 : (idx[d] == up->phys_up[d] ? -1 : 0);
    int stencil = side == 0 ? 0 : 1, orient = side == 0 ? 1 : side;

    double diff[3][3] = {{0.0}};
    for (int s = 0; s < 3; s++) {
      idx_s[d] = idx[d] + (orient * offsets[stencil][s]);
      const double *qs = gkyl_array_cfetch(qarr, gkyl_range_idx(&up->range_ext, idx_s));
      is_live = is_live && !gkyl_vacuum_einstein_frame_is_excised(up->excision_threshold, qs);
      double metric[3][3];
      der_damp_symmetrise(qs, metric);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          diff[i][j] += orient * weights[stencil][s] * metric[i][j];
        }
      }
    }

    for (int k = 0; k < 3; k++) {
      double area =
        0.5 * ((cg_lo->lenr[d] * cg_lo->norm[d][k]) + (cg_up->lenr[d] * cg_up->norm[d][k]));
      double fact = area / (cg_lo->kappa * up->dx[d]);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          metric_der[k][i][j] += fact * diff[i][j];
        }
      }
    }
  }
  return is_live;
}

gkyl_vacuum_einstein_der_damp *
gkyl_vacuum_einstein_der_damp_inew(const struct gkyl_vacuum_einstein_der_damp_inp *inp)
{
  gkyl_vacuum_einstein_der_damp *up = gkyl_malloc(sizeof(*up));
  up->ndim = inp->grid->ndim;
  up->range = *inp->range;
  up->range_ext = *inp->range_ext;
  up->geom = gkyl_wave_geom_acquire(inp->geom);
  up->excision_threshold = inp->excision_threshold;
  up->kappa = inp->kappa;
  for (int d = 0; d < up->ndim; d++) {
    up->dx[d] = inp->grid->dx[d];
    up->phys_lo[d] = inp->is_physical_edge[d][0] ? 1 : INT_MIN;
    up->phys_up[d] = inp->is_physical_edge[d][1] ? inp->grid->cells[d] : INT_MAX;
  }
  return up;
}

void
gkyl_vacuum_einstein_der_damp_advance(
  const gkyl_vacuum_einstein_der_damp *up, double dt, struct gkyl_array *qarr
)
{
  // A cell takes only the symmetric part of the metric of the other cells, which the update leaves
  // as it is: the order of the cells does not matter.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    double *q = gkyl_array_fetch(qarr, gkyl_range_idx(&up->range_ext, iter.idx));
    if (gkyl_vacuum_einstein_frame_is_excised(up->excision_threshold, q)) {
      continue;
    }

    double metric_der[3][3][3];
    bool is_live = der_damp_metric_der(up, iter.idx, qarr, metric_der);
    double fact = is_live ? -expm1(-up->kappa * q[9] * dt) : 0.0;

    double metric[3][3], extrinsic_curvature[3][3];
    der_damp_symmetrise(&q[0], metric);
    der_damp_symmetrise(&q[10], extrinsic_curvature);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        q[(3 * i) + j] = metric[i][j];
        q[10 + (3 * i) + j] = extrinsic_curvature[i][j];
      }
    }

    double der_change[3][3][3];
    for (int k = 0; k < 3; k++) {
      double *der = &q[19 + (9 * k)], der_sym[3][3];
      der_damp_symmetrise(der, der_sym);
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          double der_new = der_sym[i][j] - (fact * (der_sym[i][j] - (0.5 * metric_der[k][i][j])));
          der_change[k][i][j] = der_new - der[(3 * i) + j];
          der[(3 * i) + j] = der_new;
        }
      }
    }

    double inv_metric[3][3];
    gkyl_vacuum_einstein_frame_inv_spatial_metric(q, inv_metric);
    for (int i = 0; i < 3; i++) {
      for (int r = 0; r < 3; r++) {
        for (int s = 0; s < 3; s++) {
          q[49 + i] += inv_metric[r][s] * (der_change[i][r][s] - der_change[s][r][i]);
        }
      }
    }
  }
}

void
gkyl_vacuum_einstein_der_damp_release(gkyl_vacuum_einstein_der_damp *up)
{
  gkyl_wave_geom_release(up->geom);
  gkyl_free(up);
}
