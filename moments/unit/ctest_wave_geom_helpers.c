#include <math.h>
#include <acutest.h>
#include <../zero/wave_geom.c>

static void
test_geom_helpers_tri_ho()
{
  struct gkyl_vec3 p1 = gkyl_vec3_new(1, 1, 2);
  struct gkyl_vec3 p2 = gkyl_vec3_new(-2, 4, 3);
  struct gkyl_vec3 p3 = gkyl_vec3_new(-2, -2, 4);

  double area = triangle_area(p1, p2, p3);

  TEST_CHECK(gkyl_compare_double(area, 10.173494974687902, 1e-15));
}

static void
test_geom_helpers_planar_quad_1_ho()
{
  struct gkyl_vec3 p1 = gkyl_vec3_new(0, 0, 0);
  struct gkyl_vec3 p2 = gkyl_vec3_new(1, 2, 3);
  struct gkyl_vec3 p3 = gkyl_vec3_new(5, 7, 9);
  struct gkyl_vec3 p4 = gkyl_vec3_new(4, 5, 6);

  struct gkyl_vec3 norm;

  double area = planar_quad_area_norm(p1, p2, p3, p4, &norm);

  TEST_CHECK(gkyl_compare_double(area, 3 * sqrt(6), 1e-15));

  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(norm), 1, 1e-15));

  struct gkyl_vec3 v12 = gkyl_vec3_sub(p2, p1);
  struct gkyl_vec3 v23 = gkyl_vec3_sub(p3, p2);
  struct gkyl_vec3 v34 = gkyl_vec3_sub(p4, p3);
  struct gkyl_vec3 v41 = gkyl_vec3_sub(p1, p2);
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v12), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v23), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v34), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v41), 0, 1e-15));
}

static void
test_geom_helpers_quad_1_ho()
{
  struct gkyl_vec3 p1 = gkyl_vec3_new(0, 0, 0);
  struct gkyl_vec3 p2 = gkyl_vec3_new(1, 2, 3);
  struct gkyl_vec3 p3 = gkyl_vec3_new(5, 7, 9);
  struct gkyl_vec3 p4 = gkyl_vec3_new(4, 5, 6);

  struct gkyl_vec3 norm, tau1, tau2;

  double area = quad_area_norm_tang(p1, p2, p3, p4, &norm, &tau1, &tau2);

  TEST_CHECK(gkyl_compare_double(area, 3 * sqrt(6), 1e-15));

  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(norm), 1, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(tau1), 1, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(tau2), 1, 1e-15));

  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, tau1), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, tau2), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(tau1, tau2), 0, 1e-15));

  struct gkyl_vec3 cross = gkyl_vec3_cross(tau1, tau2);
  TEST_CHECK(gkyl_compare_double(cross.x[0], norm.x[0], 1e-15));
  TEST_CHECK(gkyl_compare_double(cross.x[1], norm.x[1], 1e-15));
  TEST_CHECK(gkyl_compare_double(cross.x[2], norm.x[2], 1e-15));

  struct gkyl_vec3 v12 = gkyl_vec3_sub(p2, p1);
  struct gkyl_vec3 v23 = gkyl_vec3_sub(p3, p2);
  struct gkyl_vec3 v34 = gkyl_vec3_sub(p4, p3);
  struct gkyl_vec3 v41 = gkyl_vec3_sub(p1, p2);
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v12), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v23), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v34), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, v41), 0, 1e-15));
}

static void
test_geom_helpers_quad_2_ho()
{
  struct gkyl_vec3 p1 = gkyl_vec3_new(9., 3., 4.);
  struct gkyl_vec3 p2 = gkyl_vec3_new(9., 8., 7.);
  struct gkyl_vec3 p3 = gkyl_vec3_new(5., 2., 4.);
  struct gkyl_vec3 p4 = gkyl_vec3_new(7., 9., 9.);

  struct gkyl_vec3 norm, tau1, tau2;

  double area = quad_area_norm_tang(p1, p2, p3, p4, &norm, &tau1, &tau2);

  TEST_CHECK(gkyl_compare_double(area, 5.099019513592786, 1e-15));

  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(norm), 1, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(tau1), 1, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_len(tau2), 1, 1e-15));

  TEST_CHECK(gkyl_compare_double(norm.x[0], -0.196116, 1e-5));
  TEST_CHECK(gkyl_compare_double(norm.x[1], 0.784465, 1e-5));
  TEST_CHECK(gkyl_compare_double(norm.x[2], -0.588348, 1e-5));

  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, tau1), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(norm, tau2), 0, 1e-15));
  TEST_CHECK(gkyl_compare_double(gkyl_vec3_dot(tau1, tau2), 0, 1e-15));

  struct gkyl_vec3 cross = gkyl_vec3_cross(tau1, tau2);
  TEST_CHECK(gkyl_compare_double(cross.x[0], norm.x[0], 1e-15));
  TEST_CHECK(gkyl_compare_double(cross.x[1], norm.x[1], 1e-15));
  TEST_CHECK(gkyl_compare_double(cross.x[2], norm.x[2], 1e-15));
}

static void
test_geom_helpers_vol_hexa_1_ho()
{
  struct gkyl_vec3 verts[8] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                               {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

  double vol = vol_hexa(verts);
  TEST_CHECK(gkyl_compare_double(vol, 1, 1e-15));
}

// Volume of the solid bounded by the six bilinear faces of a hexahedron, from the divergence
// theorem: (1/3) of the integral of x . n over the faces, with two Gauss-Legendre nodes per
// coordinate of each face (exact: the integrand is of degree two in each).
static double
vol_from_faces(const struct gkyl_vec3 *verts)
{
  // vertices of each face, counter-clockwise seen from outside
  const int face[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 4, 7, 3},
                          {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 7, 6, 2}};
  const double node[2] = {0.5 - 0.5 / sqrt(3.0), 0.5 + 0.5 / sqrt(3.0)};
  double vol = 0.0;
  for (int f = 0; f < 6; ++f) {
    const struct gkyl_vec3 a = verts[face[f][0]], b = verts[face[f][1]];
    const struct gkyl_vec3 c = verts[face[f][2]], d = verts[face[f][3]];
    for (int nu = 0; nu < 2; ++nu) {
      for (int nv = 0; nv < 2; ++nv) {
        double u = node[nu], v = node[nv];
        struct gkyl_vec3 pos, du, dv;
        for (int k = 0; k < 3; ++k) {
          pos.x[k] = (1 - u) * (1 - v) * a.x[k] + u * (1 - v) * b.x[k] + u * v * c.x[k] +
                     (1 - u) * v * d.x[k];
          du.x[k] = (1 - v) * (b.x[k] - a.x[k]) + v * (c.x[k] - d.x[k]);
          dv.x[k] = (1 - u) * (d.x[k] - a.x[k]) + u * (c.x[k] - b.x[k]);
        }
        vol += 0.25 * gkyl_vec3_dot(pos, gkyl_vec3_cross(du, dv)) / 3.0;
      }
    }
  }
  return fabs(vol);
}

// A hexahedron whose faces are not planar: the volume is that of the solid its bilinear faces
// bound.
static void
test_geom_helpers_vol_hexa_2_ho()
{
  struct gkyl_vec3 verts[8] = {{0.37, 0.07, 0.21}, {1.16, 0.2, 0.29},  {1.33, 1.18, 0.23},
                               {0.01, 1.21, 0.28}, {0.38, 0.36, 1.02}, {1.19, 0.11, 1.01},
                               {1.04, 1.23, 1.14}, {0.22, 1.2, 1.18}};

  double vol = vol_hexa(verts);
  TEST_CHECK(gkyl_compare_double(vol, vol_from_faces(verts), 1e-14));
  TEST_MSG("volume %.16g, from the faces %.16g", vol, vol_from_faces(verts));
}

// The unit cube with one vertex moved by (a, b, c): the trilinear map is x + (a, b, c) x y z, whose
// Jacobian determinant 1 + a y z + b x z + c x y integrates to 1 + (a + b + c) / 4.
static void
test_geom_helpers_vol_hexa_moved_vertex()
{
  double a = 0.3, b = -0.2, c = 0.25;
  struct gkyl_vec3 verts[8] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1 + a, 1 + b, 1 + c},
    {0, 1, 1}
  };
  double vol = vol_hexa(verts);
  TEST_CHECK(gkyl_compare_double(vol, 1.0 + 0.25 * (a + b + c), 1e-15));
  TEST_MSG("volume %.16g", vol);
}

// A hexahedron and its mirror image in the plane x = 0 (vertices relabelled as the cell on the
// other side of the plane has them) have the same volume.
static void
test_geom_helpers_vol_hexa_mirror()
{
  struct gkyl_vec3 verts[8] = {{0.37, 0.07, 0.21}, {1.16, 0.2, 0.29},  {1.33, 1.18, 0.23},
                               {0.01, 1.21, 0.28}, {0.38, 0.36, 1.02}, {1.19, 0.11, 1.01},
                               {1.04, 1.23, 1.14}, {0.22, 1.2, 1.18}};
  const int image[8] = {1, 0, 3, 2, 5, 4, 7, 6};
  struct gkyl_vec3 mirror[8];
  for (int i = 0; i < 8; ++i) {
    mirror[image[i]] = gkyl_vec3_new(-verts[i].x[0], verts[i].x[1], verts[i].x[2]);
  }
  TEST_CHECK(gkyl_compare_double(vol_hexa(verts), vol_hexa(mirror), 1e-15));
  TEST_MSG("volume %.16g, of the mirror image %.16g", vol_hexa(verts), vol_hexa(mirror));
}

TEST_LIST = {
  {"geom_helpers_triangle_ho", test_geom_helpers_tri_ho},
  {"geom_helpers_parallelogram_as_planar_quad_ho", test_geom_helpers_planar_quad_1_ho},
  {"geom_helpers_parallelogram_as_quad_ho", test_geom_helpers_quad_1_ho},
  {"geom_helpers_quad_ho", test_geom_helpers_quad_2_ho},
  {"geom_helpers_vol_hexa_1_ho", test_geom_helpers_vol_hexa_1_ho},
  {"geom_helpers_vol_hexa_2_ho", test_geom_helpers_vol_hexa_2_ho},
  {"geom_helpers_vol_hexa_moved_vertex", test_geom_helpers_vol_hexa_moved_vertex},
  {"geom_helpers_vol_hexa_mirror", test_geom_helpers_vol_hexa_mirror},
  {NULL, NULL}
};
