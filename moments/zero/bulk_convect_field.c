#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_bulk_convect_field.h>
#include <gkyl_wave_geom.h>

// A face of the cells i-1 and i, the lower one of the cell i. Its normal N has the length of the
// ratio of the physical to the computational area of the face.
struct convect_face {
  double jump; // N.(E_i - E_(i-1)).
  double vel[3]; // Velocity at the face.
  double speed; // Its component N.w.
  double dtdx; // dt/dx over the ratio of the physical to the computational volume at the face.
};

struct gkyl_bulk_convect_field {
  struct gkyl_rect_grid grid; // Grid.
  struct gkyl_range range, range_ext; // Update range and the range of the arrays.
  struct gkyl_wave_geom *geom; // Geometry of the faces in the physical coordinates.
  struct gkyl_array *mask; // Cells with a negative value are left as they are (may be 0).
  struct convect_face *faces; // Faces of a line of cells.
};

gkyl_bulk_convect_field *
gkyl_bulk_convect_field_inew(const struct gkyl_bulk_convect_field_inp *inp)
{
  gkyl_bulk_convect_field *up = gkyl_malloc(sizeof(*up));
  up->grid = *inp->grid;
  up->range = *inp->range;
  up->range_ext = *inp->range_ext;
  // the coordinates of a spacetime are those of the mapping: no metric enters
  up->geom = gkyl_wave_geom_new(&up->grid, &up->range_ext, inp->mapc2p, inp->c2p_ctx, false);
  up->mask = inp->mask ? gkyl_array_acquire(inp->mask) : 0;

  int num_cells = 0;
  for (int d = 0; d < up->range_ext.ndim; ++d) {
    int shape = gkyl_range_shape(&up->range_ext, d);
    num_cells = shape > num_cells ? shape : num_cells;
  }
  up->faces = gkyl_malloc(sizeof(struct convect_face[num_cells + 1]));
  return up;
}

// Limiter of the correction of second order: monotonized-centered.
static double
convect_limiter(double r)
{
  return fmax(0.0, fmin(fmin(0.5 * (1.0 + r), 2.0), 2.0 * r));
}

// Limiter of the face i.
static double
convect_face_limiter(const struct convect_face *face, int i)
{
  if (face[i].jump == 0.0) {
    return 0.0;
  }
  return convect_limiter(face[face[i].speed >= 0.0 ? i - 1 : i + 1].jump / face[i].jump);
}

// Change of the field of a cell due to its face i, per dt/dx: the part of the fluctuation w N.(jump
// of E) that goes into the cell, and the correction of second order. The latter has the derivative
// of the change of the first order along the flow, w N.d/dx, with the velocity and the normal of the
// cell, not those of the face, in front of the derivative: it would leave an error of first order in
// the time step where they vary.
static void
convect_face_change(
  const struct convect_face *face, int i, bool is_lower, const double *vel, const double *norm,
  double *change
)
{
  const struct convect_face *f = &face[i];
  double limit = convect_face_limiter(face, i);
  double side = is_lower ? -1.0 : 1.0, up = f->speed >= 0.0 ? 1.0 : -1.0;
  double cfl = f->dtdx * (norm[0] * f->vel[0] + norm[1] * f->vel[1] + norm[2] * f->vel[2]);
  double first = 0.5 * (1.0 - side * up) + 0.5 * side * up * limit;
  double second = -0.5 * side * cfl * limit;
  for (int c = 0; c < 3; ++c) {
    change[c] += f->jump * (first * f->vel[c] + second * vel[c]);
  }
}

// Is this cell left as it is?
static bool
convect_is_masked(const gkyl_bulk_convect_field *up, long loc)
{
  return up->mask && ((const double *)gkyl_array_cfetch(up->mask, loc))[0] < 0.0;
}

void
gkyl_bulk_convect_field_add_divergence(
  const gkyl_bulk_convect_field *up, int dir, const struct gkyl_array *em, struct gkyl_array *div
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->range_ext, iter.idx);
    if (convect_is_masked(up, loc)) {
      continue;
    }
    // half of the jumps at the lower and the upper face of the cell
    double sum = 0.0;
    for (int side = 0; side < 2; ++side) {
      int idxl[GKYL_MAX_CDIM], idxr[GKYL_MAX_CDIM];
      gkyl_copy_int_arr(up->range.ndim, iter.idx, idxl);
      gkyl_copy_int_arr(up->range.ndim, iter.idx, idxr);
      idxl[dir] += side - 1;
      idxr[dir] += side;
      long locl = gkyl_range_idx(&up->range_ext, idxl);
      long locr = gkyl_range_idx(&up->range_ext, idxr);
      if (convect_is_masked(up, locl) || convect_is_masked(up, locr)) {
        continue;
      }
      const double *eml = gkyl_array_cfetch(em, locl), *emr = gkyl_array_cfetch(em, locr);
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(up->geom, idxr);
      for (int c = 0; c < 3; ++c) {
        sum += 0.5 * cg->lenr[dir] * cg->norm[dir][c] * (emr[c] - eml[c]);
      }
    }
    double *d = gkyl_array_fetch(div, loc);
    d[0] += sum / (up->grid.dx[dir] * gkyl_wave_geom_get(up->geom, iter.idx)->kappa);
  }
}

void
gkyl_bulk_convect_field_advance(
  gkyl_bulk_convect_field *up, int dir, double dt, const struct gkyl_array *vel,
  struct gkyl_array *em
)
{
  int lo = up->range.lower[dir], hi = up->range.upper[dir];
  double dtdx = dt / up->grid.dx[dir];
  // face[i] is the lower face of the cell i
  struct convect_face *face = up->faces - (lo - 1);

  struct gkyl_range perp_range;
  gkyl_range_shorten_from_above(&perp_range, &up->range, dir, 1);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &perp_range);
  while (gkyl_range_iter_next(&iter)) {
    int idxl[GKYL_MAX_CDIM], idxr[GKYL_MAX_CDIM];
    gkyl_copy_int_arr(up->range.ndim, iter.idx, idxl);
    gkyl_copy_int_arr(up->range.ndim, iter.idx, idxr);

    // the faces of the line, and one more on each side for the limiter
    for (int i = lo - 1; i <= hi + 2; ++i) {
      idxl[dir] = i - 1;
      idxr[dir] = i;
      long locl = gkyl_range_idx(&up->range_ext, idxl), locr = gkyl_range_idx(&up->range_ext, idxr);
      struct convect_face *f = &face[i];
      *f = (struct convect_face){0};
      if (convect_is_masked(up, locl) || convect_is_masked(up, locr)) {
        continue;
      }
      const double *eml = gkyl_array_cfetch(em, locl), *emr = gkyl_array_cfetch(em, locr);
      const double *vl = gkyl_array_cfetch(vel, locl), *vr = gkyl_array_cfetch(vel, locr);
      const struct gkyl_wave_cell_geom *cgl = gkyl_wave_geom_get(up->geom, idxl),
                                       *cgr = gkyl_wave_geom_get(up->geom, idxr);
      for (int c = 0; c < 3; ++c) {
        double norm = cgr->lenr[dir] * cgr->norm[dir][c];
        f->jump += norm * (emr[c] - eml[c]);
        f->vel[c] = 0.5 * (vl[c] + vr[c]);
        f->speed += norm * f->vel[c];
      }
      f->dtdx = 2.0 * dtdx / (cgl->kappa + cgr->kappa);
    }

    for (int i = lo; i <= hi; ++i) {
      idxr[dir] = i;
      long loc = gkyl_range_idx(&up->range_ext, idxr);
      if (convect_is_masked(up, loc)) {
        continue;
      }
      // The upper face of the cell belongs to the next one.
      idxl[dir] = i + 1;
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(up->geom, idxr),
                                       *cg_next = gkyl_wave_geom_get(up->geom, idxl);
      double norm[3], change[3] = {0.0, 0.0, 0.0};
      for (int c = 0; c < 3; ++c) {
        norm[c] =
          0.5 * (cg->lenr[dir] * cg->norm[dir][c] + cg_next->lenr[dir] * cg_next->norm[dir][c]);
      }
      const double *w = gkyl_array_cfetch(vel, loc);
      convect_face_change(face, i, true, w, norm, change);
      convect_face_change(face, i + 1, false, w, norm, change);
      double *q = gkyl_array_fetch(em, loc);
      for (int c = 0; c < 3; ++c) {
        q[c] -= dtdx / cg->kappa * change[c];
      }
    }
  }
}

void
gkyl_bulk_convect_field_release(gkyl_bulk_convect_field *up)
{
  gkyl_wave_geom_release(up->geom);
  if (up->mask) {
    gkyl_array_release(up->mask);
  }
  gkyl_free(up->faces);
  gkyl_free(up);
}
