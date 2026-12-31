#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_evalf_def.h>
#include <gkyl_math.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// Geometry information for lower surfaces (left, bottom, front) for a cell
struct gkyl_dg_surf_geom {
  struct gkyl_vec3 x; // position of the node: the cubic map at the node (components beyond ndim 0)
  double area_elem; // area element: Jc*norm(e^d), where e^d is dual normal
  struct gkyl_vec3 norm; // norm is the normal to face perp to direction 'd'
  // tau1 X tau2 = norm are tangents to face perp to direction 'd'
  struct gkyl_vec3 tau1, tau2;
};

// Geometry information for a single cell
struct gkyl_dg_vol_geom {
  struct gkyl_vec3 x; // position of the node: the cubic map at the node (components beyond ndim 0)
  struct gkyl_vec3 tang[3]; // tangent vectors, e_i
  struct gkyl_vec3 dual[3]; // dual vectors, e^i
  double Jc; // Jacobian = e_1*(e_2 X e_3)  = 1/e^1*(e^2 X e^3)
};

// geometry information over a range of cells:
struct gkyl_dg_geom {
  struct gkyl_range range; // range over which geometry is defined
  struct gkyl_range surf_quad_range; // range for indexing surface nodes
  struct gkyl_range vol_quad_range; // range for indexing volume nodes

  // index weights and ords arrays below using the appropriate
  // methods below

  // weights and ordinates for surface quadrature
  double *surf_weights, *surf_ords;
  // weights and ordinates for surface quadrature
  double *vol_weights, *vol_ords;

  struct gkyl_array *surf_geom[GKYL_MAX_CDIM]; // surface geometry in dir 'd' in each cell
  struct gkyl_array *vol_geom; // cell geometry

  uint32_t flags;
  struct gkyl_ref_count ref_count;
  struct gkyl_dg_geom *on_dev; // pointer to itself or device object
};

// Input for constructing geometry with mapc2p
struct gkyl_dg_geom_inp {
  const struct gkyl_rect_grid *grid; // grid over which geometry needs to be defined
  struct gkyl_range *range; // range of grid: this needs to be extended grid
  bool skip_geometry_creation; // true if only allocation is needed (geom must be computed eleswhere)
  int nquad; // number of quadrature points in each direction (at most 7)
  // number of quadrature points in each direction of a face (at most 7), or 0 for nquad
  int nquad_surf;
  // number of Gauss-Lobatto nodes in each direction of the curl form of J e^i in 3D (at most 8),
  // or 0 for nquad + 1
  int ncurl;
  evalf_t mapc2p; // mapping function: set mapc2p = 0 to use identity map
  void *ctx; // context for use in mapc2p
  bool use_gpu; // does this live on the GPU?
};

// Cubic interpolant of mapc2p in one cell of a grid: the data of gkyl_dg_geom_map_cell_eval.
struct gkyl_dg_geom_map_cell {
  bool is_set; // Whether the data are those of the cell idx.
  int idx[GKYL_MAX_CDIM]; // Cell.
  double cvd[8 * 3 * 8]; // Vertex data of the cell: 2^3 vertices, 3 components, 2^3 derivatives.
};

/**
 * Set the cubic interpolant of mapc2p in a cell of a grid: the C^1 tensor-product cubic Hermite
 * interpolant that gkyl_dg_geom_new makes, from the same vertex data (mapc2p is evaluated up to
 * 0.2 dx beyond the vertices of the cell). The cell may lie beyond the grid.
 *
 * @param cell On output, the cubic of the cell.
 * @param grid Grid.
 * @param mapc2p Mapping function.
 * @param ctx Context of mapc2p.
 * @param idx Cell.
 */
void gkyl_dg_geom_map_cell_set(
  struct gkyl_dg_geom_map_cell *cell, const struct gkyl_rect_grid *grid, evalf_t mapc2p, void *ctx,
  const int *idx
);

/**
 * Position and tangent vectors of the cubic interpolant of mapc2p at a point of a cell: the
 * position x of the cubic and tang[k] = d x / d xi_k along the computational coordinates xi (the
 * unit vector of direction k for k beyond the dimension of the grid). The tangents are continuous
 * from cell to cell.
 *
 * @param cell Cubic of the cell (gkyl_dg_geom_map_cell_set).
 * @param grid Grid.
 * @param eta Point in the reference coordinates of the cell, [-1, 1] in each direction.
 * @param x On output, the position (components beyond the dimension of the grid 0).
 * @param tang On output, the tangent vectors.
 */
void gkyl_dg_geom_map_cell_eval(
  const struct gkyl_dg_geom_map_cell *cell, const struct gkyl_rect_grid *grid, const double *eta,
  struct gkyl_vec3 *x, struct gkyl_vec3 tang[3]
);

/**
 * Frame and area element of a surface node of a face normal to direction d, as gkyl_wave_geom
 * makes the frame of a face: the normal J e^d / |J e^d|, the first tangent tau1 that a tangent
 * vector of the map gives, projected on the face and normalized (e_1 in 1D; e_1 and e_0 on the
 * faces normal to directions 0 and 1 in 2D; e_1, e_2 and e_0 on the faces normal to directions 0, 1
 * and 2 in 3D), tau2 = norm x tau1, and the area element |J e^d|.
 *
 * @param ndim Number of dimensions of the grid.
 * @param d Direction the face is normal to.
 * @param jac_dual J e^d at the node.
 * @param tang Tangent vectors e_i at the node.
 * @param sg On output, norm, tau1, tau2 and area_elem (the position x is not set).
 */
void gkyl_dg_geom_surf_frame(
  int ndim, int d, struct gkyl_vec3 jac_dual, const struct gkyl_vec3 tang[3],
  struct gkyl_dg_surf_geom *sg
);

/**
 * Create a new DG geometry object from mapc2p.
 *
 * Unless skip_geometry_creation is set, the geometry is computed in every cell of the range at
 * the Gauss-Legendre nodes: the volume nodes of the cell (nquad per direction) and the surface
 * nodes of its lower faces (nquad_surf per direction of a face). The map is represented in each cell by the C^1 tensor-product cubic Hermite interpolant
 * of vertex data: the first ndim components of mapc2p at the vertices and its first and mixed
 * derivatives, from fourth-order central differences with step 0.1 dx. mapc2p is evaluated up to
 * 0.2 dx beyond the vertices of the range. The position x of a node is the cubic at the node,
 * and its tangents the derivatives of the cubic. In 1D and 2D, J e^i is the cross product of the
 * cubic's tangents; in 3D, it is the invariant curl form of Kopriva (2006), interpolated on
 * ncurl Gauss-Lobatto nodes in each direction (nquad + 1 if ncurl is 0), so that the geometry of
 * a rotated map is the rotated geometry of the map in every dimension. The face normal is
 * J e^d / |J e^d| and its area element |J e^d|. The frame (norm, tau1, tau2) of a face is that of
 * gkyl_dg_geom_surf_frame (in 2D, tau2 is ez and -ez on the faces normal to directions 0 and 1).
 *
 * @param inp Inputs for use in constructing geometry
 */
struct gkyl_dg_geom *gkyl_dg_geom_new(const struct gkyl_dg_geom_inp *inp);

/**
 * Create a new DG geometry object from host object. 
 *
 * @param up_host geometry object on host
 * @param inp Inputs for use in constructing geometry
 * @param use_gpu whether to use gpu
 */
struct gkyl_dg_geom *gkyl_dg_geom_new_from_host(
  const struct gkyl_dg_geom_inp *inp, struct gkyl_dg_geom *up_host, bool use_gpu
);

struct gkyl_dg_geom *gkyl_dg_geom_cu_dev_new_from_host(
  const struct gkyl_dg_geom_inp *inp, struct gkyl_dg_geom *up_host
);

/**
 * Acquire pointer to geometry object. The pointer must be released
 * using gkyl_dg_geom_release method.
 *
 * @param dgg Geometry to which a pointer is needed
 * @return Pointer to acquired geometry
 */
struct gkyl_dg_geom *gkyl_dg_geom_acquire(const struct gkyl_dg_geom *dgg);

/**
 * Write out geometry data to file. The "fprefix" is the prefix of the
 * set of file names.
 *
 * @param dgg Geometry to which a pointer is needed
 * @param fname Name of output file to write
 */
void gkyl_dg_geom_write(const struct gkyl_dg_geom *dgg, const char *fprefix);

/**
 * Get pointer to geometry on the surface normal to 'd' given by idx
 * into the range over which the geometry was constructed. The
 * returned array needs to be further indexed to fetch the specific
 * struct at a quadrature point
 *
 * @param dgg DG geometry object
 * @param d Direction to which surface is perpendicular
 * @param idx Index into grid
 * @return Pointer to surface geometry at all quadrature nodes in cell @a idx
 */
GKYL_CU_DH static inline const struct gkyl_dg_surf_geom *
gkyl_dg_geom_get_surf(const struct gkyl_dg_geom *dgg, int d, const int *idx)
{
  return (const struct gkyl_dg_surf_geom *)gkyl_array_cfetch(
    dgg->surf_geom[d], gkyl_range_idx(&dgg->range, idx)
  );
}

/**
 * Get linear index into surface quadrature node corresponding to
 * multi-dimensional index @a sidx.
 *
 * @param dgg DG geometry object
 * @param sidx Index (ndim-1) of surface quadrature node
 * @return Weight at surface quadrature node
 */
GKYL_CU_DH static inline long
gkyl_dg_geom_surf_quad_idx(const struct gkyl_dg_geom *dgg, const int *sidx)
{
  return gkyl_range_idx(&dgg->surf_quad_range, sidx);
}

/**
 * Get weight for surface quadrature node corresponding to
 * multi-dimensional surface index @a sidx.
 *
 * @param dgg DG geometry object
 * @param sidx Index (ndim-1) of surface quadrature node
 * @return Weight at node
 */
GKYL_CU_DH static inline double
gkyl_dg_geom_surf_quad_weight(const struct gkyl_dg_geom *dgg, const int *sidx)
{
  return dgg->surf_weights[gkyl_dg_geom_surf_quad_idx(dgg, sidx)];
}

/**
 * Get ordinates for surface quadrature node corresponding to
 * multi-dimensional surface index @a sidx.
 *
 * @param dgg DG geometry object
 * @param sidx Index of surface quadrature node
 * @return Ordinates at nodes: ndim-1 size array
 */
GKYL_CU_DH static inline const double *
gkyl_dg_geom_surf_quad_ords(const struct gkyl_dg_geom *dgg, const int *sidx)
{
  int sdim = dgg->surf_quad_range.ndim;
  return &dgg->surf_ords[sdim * gkyl_dg_geom_surf_quad_idx(dgg, sidx)];
}

/**
 * Get pointer to geometry in cell given by idx into the range over
 * which the geometry was constructed. The returned array needs to be
 * further indexed to fetch the specific struct at a quadrature point
 *
 * @param dgg DG geometry object
 * @param idx Index into grid
 * @return Pointer to cell geometry at all quadrature nodes in cell @a idx
 */
GKYL_CU_DH static inline const struct gkyl_dg_vol_geom *
gkyl_dg_geom_get_vol(const struct gkyl_dg_geom *dgg, const int *idx)
{
  return (const struct gkyl_dg_vol_geom *)gkyl_array_cfetch(
    dgg->vol_geom, gkyl_range_idx(&dgg->range, idx)
  );
}

/**
 * Get linear index into volume quadrature node corresponding to
 * multi-dimensional index @a vidx.
 *
 * @param dgg DG geometry object
 * @param vidx Index of volume quadrature node
 * @return Linear index for indexing volume quadrature array
 */
GKYL_CU_DH static inline long
gkyl_dg_geom_vol_quad_idx(const struct gkyl_dg_geom *dgg, const int *vidx)
{
  return gkyl_range_idx(&dgg->vol_quad_range, vidx);
}

/**
 * Get weight for volume quadrature node corresponding to
 * multi-dimensional vol index @a vidx.
 *
 * @param dgg DG geometry object
 * @param vidx Index of volume quadrature node
 * @return Weight at node
 */
GKYL_CU_DH static inline double
gkyl_dg_geom_vol_quad_weight(const struct gkyl_dg_geom *dgg, const int *vidx)
{
  return dgg->vol_weights[gkyl_dg_geom_vol_quad_idx(dgg, vidx)];
}

/**
 * Get ordinates for volume quadrature node corresponding to
 * multi-dimensional volume index @a sidx.
 *
 * @param dgg DG geometry object
 * @param vidx Index of volume quadrature node
 * @return Ordinates at nodes: ndim size array
 */
GKYL_CU_DH static inline const double *
gkyl_dg_geom_vol_quad_ords(const struct gkyl_dg_geom *dgg, const int *vidx)
{
  int ndim = dgg->vol_quad_range.ndim;
  return &dgg->vol_ords[ndim * gkyl_dg_geom_vol_quad_idx(dgg, vidx)];
}

/**
 * Project a function of the position times the Jacobian on a basis in the cells of a range, by the
 * Gauss-Legendre quadrature of the volume nodes of the geometry: component c of out is
 * sum_n w_n Jc_n f_c(x_n) phi_k(eta_n), with x_n the position of node n (struct gkyl_dg_vol_geom).
 * With f = 1 this is the projection of the Jacobian, Pi(J). Host function and host arrays.
 *
 * @param dgg DG geometry object (host).
 * @param basis Basis functions (host).
 * @param range Range of the cells: a sub-range of the range of out and of the geometry.
 * @param tm Time at which f is evaluated.
 * @param func Function f of the time and the position.
 * @param ctx Context of func.
 * @param num_ret_vals Number of components of f.
 * @param out Output projection (num_ret_vals times the number of basis functions per cell).
 */
void gkyl_dg_geom_proj_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  double tm, evalf_t func, void *ctx, int num_ret_vals, struct gkyl_array *out
);

/**
 * Values of the projection of the Jacobian Pi(J) (gkyl_dg_geom_proj_jac with f = 1) at the nodes
 * of the tensor Gauss-Legendre quadrature with nquad points in each direction: component n of out
 * in a cell is Pi(J) at node n, the nodes in the row-major order of their index range (the last
 * direction fastest). With the nquad of the geometry the nodes are its volume nodes, and the
 * values are the factors of gkyl_dg_geom_divide_jac and gkyl_dg_geom_rescale_jac. Host function
 * and host arrays.
 *
 * @param dgg DG geometry object (host).
 * @param basis Basis functions (host).
 * @param range Range of the cells: a sub-range of the range of out and of the geometry.
 * @param nquad Number of nodes in each direction.
 * @param out Output values, nquad^ndim components.
 */
void gkyl_dg_geom_proj_jac_nodal(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int nquad, struct gkyl_array *out
);

/**
 * Divide fields densitized by the Jacobian by the projection of the Jacobian Pi(J)
 * (gkyl_dg_geom_proj_jac with f = 1), node by node: out is the projection, by the Gauss-Legendre
 * quadrature of the volume nodes of the geometry, of the values of in at the nodes times
 * 1/Pi(J) at the nodes. Host function and host arrays.
 *
 * @param dgg DG geometry object (host).
 * @param basis Basis functions (host).
 * @param range Range of the cells: a sub-range of the range of in, out and the geometry.
 * @param num_comp Number of fields (each of the number of basis functions).
 * @param in Input fields times the Jacobian.
 * @param out Output fields.
 */
void gkyl_dg_geom_divide_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int num_comp, const struct gkyl_array *in, struct gkyl_array *out
);

/**
 * Multiply fields by the projection of the Jacobian Pi(J), node by node: out is the projection,
 * by the Gauss-Legendre quadrature of the volume nodes of the geometry, of the values of in at
 * the nodes times Pi(J) at the nodes. With a tensor basis and as many nodes per direction as basis
 * functions it inverts gkyl_dg_geom_divide_jac to round-off. Host function and host arrays.
 *
 * @param dgg DG geometry object (host).
 * @param basis Basis functions (host).
 * @param range Range of the cells: a sub-range of the range of in, out and the geometry.
 * @param num_comp Number of fields (each of the number of basis functions).
 * @param in Input fields.
 * @param out Output fields times the Jacobian.
 */
void gkyl_dg_geom_rescale_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int num_comp, const struct gkyl_array *in, struct gkyl_array *out
);

/**
 * Release geometry object.
 *
 * @param dgg Dg geometry object to release.
 */
void gkyl_dg_geom_release(const struct gkyl_dg_geom *dgg);
