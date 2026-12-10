#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>

static void
dg_metric_records_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_metric_records *rec = container_of(ref, struct gkyl_dg_metric_records, ref_count);
  gkyl_array_release(rec->face);
  gkyl_array_release(rec->vol);
  gkyl_free(rec);
}

// Host array of the values at the surface nodes of the faces of direction dir.
static const struct gkyl_array *
dg_metric_records_surf_host(const struct gkyl_surf_and_vol_node_arrays *arr, int dir)
{
  return dir == 0 ? arr->nodal_arr_surf_x_host :
                    (dir == 1 ? arr->nodal_arr_surf_y_host : arr->nodal_arr_surf_z_host);
}

// Lapse, shift and spatial metric of node n of a cell from the values at its num_nodes nodes
// (value c of node n at n + num_nodes c; the metric in the order xx, xy, xz, yy, yz, zz).
static void
dg_metric_records_metric_point(
  const double *lapse, const double *shift, const double *h_ij, int num_nodes, int n,
  struct gkyl_gr_metric_point *mp
)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  *mp = (struct gkyl_gr_metric_point){0};
  mp->lapse = lapse[n];
  for (int i = 0; i < 3; ++i) {
    mp->shift[i] = shift[i * num_nodes + n];
  }
  for (int c = 0; c < 6; ++c) {
    int i = comp[c][0], j = comp[c][1];
    mp->metric[i][j] = mp->metric[j][i] = h_ij[c * num_nodes + n];
  }
}

// The records array: the host array, or on the GPU a device copy of it (the host array is then
// released).
static struct gkyl_array *
dg_metric_records_to_dev(struct gkyl_array *arr_ho, bool use_gpu)
{
  if (!use_gpu) {
    return arr_ho;
  }
  struct gkyl_array *arr = gkyl_array_cu_dev_new(GKYL_USER, arr_ho->esznc, arr_ho->size);
  gkyl_array_copy(arr, arr_ho);
  gkyl_array_release(arr_ho);
  return arr;
}

struct gkyl_dg_metric_records *
gkyl_dg_metric_records_new(const struct gkyl_dg_metric_records_inp *inp)
{
  struct gkyl_dg_metric_records *rec = gkyl_malloc(sizeof(*rec));

  int cdim = inp->conf_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;
  rec->cdim = cdim;
  rec->num_surf_nodes = (int)pow(poly_order + 1, cdim - 1);
  rec->num_vol_nodes = (int)pow(poly_order + 1, cdim);

  bool is_uniform = inp->lapse == 0;
  assert(
    is_uniform ? !inp->shift && !inp->h_ij && !inp->h_ij_inv && !inp->det_h :
                 inp->shift && inp->h_ij && inp->h_ij_inv && inp->det_h
  );
  rec->stride = is_uniform ? 0 : 1;
  rec->num_face_rec = is_uniform ? 1 : rec->num_surf_nodes;
  rec->num_vol_rec = is_uniform ? 1 : rec->num_vol_nodes;
  long num_elem = is_uniform ? 1 : inp->range->volume;

  struct gkyl_array *face_ho = gkyl_array_new(
    GKYL_USER, cdim * rec->num_face_rec * sizeof(struct gkyl_gr_face_frame), num_elem
  );
  struct gkyl_array *vol_ho =
    gkyl_array_new(GKYL_USER, rec->num_vol_rec * sizeof(struct gkyl_gr_node_metric), num_elem);

  // Triples of the faces in the Cartesian chart, as the finite-volume solvers build them.
  struct gkyl_range range = *inp->range;
  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(inp->grid, &range, 0, 0, false);

  if (is_uniform) {
    // Minkowski spacetime in the Cartesian chart: the triple of each direction, with lenr 1 and
    // no shift; the identity metric at the volume nodes.
    struct gkyl_gr_metric_point mp = {0};
    mp.lapse = 1.0;
    for (int i = 0; i < 3; ++i) {
      mp.metric[i][i] = 1.0;
    }
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, range.lower);
    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_ho, 0);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_gr_metric_point_face_frame(
        &mp, flat->norm[dir], flat->tau1[dir], flat->tau2[dir], &frame[dir]
      );
    }
    struct gkyl_gr_node_metric *metric = gkyl_array_fetch(vol_ho, 0);
    *metric = (struct gkyl_gr_node_metric){
      .lapse = 1.0,
      .metric = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
      .metric_inv = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
      .sqrt_det = 1.0,
    };
  } else {
    int nsn = rec->num_surf_nodes, nvn = rec->num_vol_nodes;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range, iter.idx);
      const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, iter.idx);

      struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_ho, loc);
      for (int dir = 0; dir < cdim; ++dir) {
        const double *lapse_n =
          gkyl_array_cfetch(dg_metric_records_surf_host(inp->lapse, dir), loc);
        const double *shift_n =
          gkyl_array_cfetch(dg_metric_records_surf_host(inp->shift, dir), loc);
        const double *h_ij_n = gkyl_array_cfetch(dg_metric_records_surf_host(inp->h_ij, dir), loc);
        for (int n = 0; n < nsn; ++n) {
          struct gkyl_gr_metric_point mp;
          dg_metric_records_metric_point(lapse_n, shift_n, h_ij_n, nsn, n, &mp);
          gkyl_gr_metric_point_face_frame(
            &mp, flat->norm[dir], flat->tau1[dir], flat->tau2[dir], &frame[dir * nsn + n]
          );
        }
      }

      const double *lapse_v = gkyl_array_cfetch(inp->lapse->nodal_arr_vol_host, loc);
      const double *shift_v = gkyl_array_cfetch(inp->shift->nodal_arr_vol_host, loc);
      const double *h_ij_v = gkyl_array_cfetch(inp->h_ij->nodal_arr_vol_host, loc);
      const double *h_ij_inv_v = gkyl_array_cfetch(inp->h_ij_inv->nodal_arr_vol_host, loc);
      const double *det_h_v = gkyl_array_cfetch(inp->det_h->nodal_arr_vol_host, loc);
      struct gkyl_gr_node_metric *metric = gkyl_array_fetch(vol_ho, loc);
      for (int n = 0; n < nvn; ++n) {
        metric[n].lapse = lapse_v[n];
        for (int i = 0; i < 3; ++i) {
          metric[n].shift[i] = shift_v[i * nvn + n];
        }
        for (int c = 0; c < 6; ++c) {
          metric[n].metric[c] = h_ij_v[c * nvn + n];
          metric[n].metric_inv[c] = h_ij_inv_v[c * nvn + n];
        }
        metric[n].sqrt_det = det_h_v[n];
      }
    }
  }
  gkyl_wave_geom_release(wg);

  rec->face = dg_metric_records_to_dev(face_ho, inp->use_gpu);
  rec->vol = dg_metric_records_to_dev(vol_ho, inp->use_gpu);
  rec->ref_count = gkyl_ref_count_init(dg_metric_records_free);
  return rec;
}

struct gkyl_dg_metric_records *
gkyl_dg_metric_records_acquire(const struct gkyl_dg_metric_records *rec)
{
  gkyl_ref_count_inc(&rec->ref_count);
  return (struct gkyl_dg_metric_records *)rec;
}

void
gkyl_dg_metric_records_release(const struct gkyl_dg_metric_records *rec)
{
  gkyl_ref_count_dec(&rec->ref_count);
}
