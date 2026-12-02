#pragma once

#include <assert.h>

#include <gkyl_util.h>

/* Basis function identifiers */
enum gkyl_basis_type {
  GKYL_BASIS_MODAL_SERENDIPITY,
  GKYL_BASIS_MODAL_TENSOR,
  GKYL_BASIS_MODAL_TENSOR_HYBRID,
  GKYL_BASIS_MODAL_SER_HYBRID,
  GKYL_BASIS_MODAL_GKHYBRID,
  GKYL_BASIS_MODAL_GKHYBRID_VEL
};

typedef void (*nodal_to_modal_quad_surf_t)(const double *fnodal, double *fmodal);
typedef void (*node_quad_surf_list_t)(double *node_coords);

/**
 * Basis function object
 */
struct gkyl_basis {
  unsigned ndim, poly_order, num_basis, num_quad;
  char id[64]; // "serendipity", "tensor", "tensor_hybrid", "ser_hybrid", "gkhybrid", "gkhybrid_vel"
  enum gkyl_basis_type b_type; // identifier for basis function

  /**
 * Evaluate basis in unit cell (i.e. a hypercube with each side
 * [-1,1])
 *
 * @param z Location to evaluate basis. z \in [-1,1]^n
 * @param b On output, value of basis at 'z'
 */
  void (*eval)(const double *z, double *b);

  /**
 * Evaluate expansion at point in the logical cell (hypercube)
 *
 * @param z Location to evaluate exansion. z \in [-1,1]^n
 * @param f Expansion coefficients
 * @return Expansion evaluated at z
 */
  double (*eval_expand)(const double *z, const double *f);

  /**
 * Evaluate gradient, given expansion at point in the logical cell
 * (hypercube)
 *
 * @param dir Direction to compute gradient
 * @param z Location to evaluate exansion. z \in [-1,1]^n
 * @param f Expansion coefficients
 * @return Expansion evaluated at z
 */
  double (*eval_grad_expand)(int dir, const double *z, const double *f);

  /**
 * Flip-sign function: changes signs of input expansion cofficients by
 * changing sign of odd monomial powers in specified direction. So if
 * dir=0, all odd powers of x appearing in the expansion will have
 * sign flipped.
 *
 * @param dir Direction to flip sign
 * @param f Input expansion
 * @param fout On output, flipped version of @a f
 */
  void (*flip_odd_sign)(int dir, const double *f, double *fout);

  /**
 * Flip-sign function: changes signs of input expansion cofficients by
 * changing sign of even monomial powers in specified direction. So if dir=0, all
 * even powers of x appearing in the expansion will have sign flipped.
 *
 * @param dir Direction to flip sign
 * @param f Input expansion
 * @param fout On output, flipped version of @a f
 */
  void (*flip_even_sign)(int dir, const double *f, double *fout);

  /**
 * Construct list of nodes corresponding to this basis set. The nodes
 * coordinates are in the unit cell [-1,1]^ndim and stored such that
 * the coodinates of a node are contiguous, starting at index ndim*n,
 * n = 0, ... num_basis-1. The node_coords array must be pre-allocated
 * by the caller.
 */
  void (*node_list)(double *node_coords);

  /**
 * Given expansion coefficients on nodal basis (nodes specified by the
 * node_list method), compute modal expansion coefficients.
 *
 * @param fnodal Coefficients of nodal expansion
 * @param fmodal On output, coefficients of modal expansion
 */
  void (*nodal_to_modal)(const double *fnodal, double *fmodal);

  /**
 * Given expansion coefficients on nodes at the surface in one direction,
 * and Gauss-Legendre nodes in the other, compute modal expansion coefficients.
 *
 * @param fnodal Coefficients of nodal expansion
 * @param fmodal On output, coefficients of modal expansion
 */
  nodal_to_modal_quad_surf_t nodal_to_modal_quad_surf[3];

  /**
 * Construct list of nodes that are on the surface in one direction
 * and on Gauss-Legendre coordinates in the other. The nodes
 * coordinates are in the unit cell [-1,1]^ndim and stored such that
 * the coodinates of a node are contiguous, starting at index ndim*n,
 * n = 0, ... num_basis-1. The node_coords array must be pre-allocated
 * by the caller.
 */
  node_quad_surf_list_t node_quad_surf_list[3];

  /**
 * Given expansion coefficients on nodal basis defined by Gauss-Legendre
 * quadrature points, compute modal expansion coefficients.
 *
 * @param fquad Coefficients of nodal expansion in quadrature node basis
 * @param fmodal On output, coefficients of modal expansion
 * @param linc2 Modal component being updated (allows for parallelization over basis functions)
 */
  void (*quad_nodal_to_modal)(const double *fquad, double *fmodal, long linc2);

  /**
 * Given expansion coefficients of DG modal basis, evaluate basis at Gauss-Legendre
 * quadrature points of order p+1 (the Gauss-Legendre nodal basis).
 * 
 * @param fmodal Coefficients of modal expansion
 * @param fquad On output, evaluation of modal expansion at Gauss-Legendre quadrature nodal basis
 * @param linc2 Quadrature node being updated (allows for parallelization over quadrature points)
 */
  void (*modal_to_quad_nodal)(const double *fmodal, double *fquad, long linc2);
};

/**
 * Assign object members in modal serendipity basis object.
 *
 * @param basis Basis object to initialize
 * @param ndim Dimension of reference element.
 * @param poly_order Polynomial order.
 */
void gkyl_cart_modal_serendip(struct gkyl_basis *basis, int ndim, int poly_order);
void gkyl_cart_modal_serendip_cu_dev(struct gkyl_basis *basis, int ndim, int poly_order);

/**
 * Create new modal serendipity basis function object.
 * This basis needs to be deallocated with free/release methods.
 *
 * @param ndim Dimension of reference element.
 * @param poly_order Polynomial order.
 * @return new basis struct.
 */
struct gkyl_basis *gkyl_cart_modal_serendip_new(int ndim, int poly_order);
struct gkyl_basis *gkyl_cart_modal_serendip_cu_dev_new(int ndim, int poly_order);

/**
 * Assign object members in modal tensor-product basis object.
 *
 * @param basis Basis object to initialize
 * @param ndim Dimension of reference element.
 * @param poly_order Polynomial order.
 */
void gkyl_cart_modal_tensor(struct gkyl_basis *basis, int ndim, int poly_order);
void gkyl_cart_modal_tensor_cu_dev(struct gkyl_basis *basis, int ndim, int poly_order);

/**
 * Create new modal tensor-product basis function object.
 * This basis needs to be deallocated with free/release methods.
 *
 * @param ndim Dimension of reference element.
 * @param poly_order Polynomial order.
 * @return new basis struct.
 */
struct gkyl_basis *gkyl_cart_modal_tensor_new(int ndim, int poly_order);
struct gkyl_basis *gkyl_cart_modal_tensor_cu_dev_new(int ndim, int poly_order);

/**
 * Assign object members in the tensor hybrid basis, a full tensor product of
 * p=1 tensor basis in configuration space and p=2 tensor basis in velocity
 * space (2^cdim*3^vdim functions).
 *
 * @param basis Basis object to initialize
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 */
void gkyl_cart_modal_tensor_hybrid(struct gkyl_basis *basis, int cdim, int vdim);
void gkyl_cart_modal_tensor_hybrid_cu_dev(struct gkyl_basis *basis, int cdim, int vdim);

/**
 * Create new tensor hybrid basis, a full tensor product of p=1 tensor basis
 * in configuration space and p=2 tensor basis in velocity space.
 * This basis needs to be deallocated with free/release methods.
 *
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 * @return new basis struct.
 */
struct gkyl_basis *gkyl_cart_modal_tensor_hybrid_new(int cdim, int vdim);
struct gkyl_basis *gkyl_cart_modal_tensor_hybrid_cu_dev_new(int cdim, int vdim);

/**
 * Assign object members in the Serendipity hybrid basis, the tensor product
 * of p=1 tensor basis in configuration space and p=2 Serendipity basis in
 * velocity space: the tensor hybrid functions with at most one squared
 * velocity, in the same order.
 *
 * @param basis Basis object to initialize
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 */
void gkyl_cart_modal_ser_hybrid(struct gkyl_basis *basis, int cdim, int vdim);
void gkyl_cart_modal_ser_hybrid_cu_dev(struct gkyl_basis *basis, int cdim, int vdim);

/**
 * Create new Serendipity hybrid basis, the tensor product of p=1 tensor basis
 * in configuration space and p=2 Serendipity basis in velocity space.
 * This basis needs to be deallocated with free/release methods.
 *
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 * @return new basis struct.
 */
struct gkyl_basis *gkyl_cart_modal_ser_hybrid_new(int cdim, int vdim);
struct gkyl_basis *gkyl_cart_modal_ser_hybrid_cu_dev_new(int cdim, int vdim);

/**
 * Assign object members in hybrid basis for use in gyrokinetics p=1
 * simulations. These basis have the v_par^2 monomial and its tensor
 * product with other monomials included. 
 *
 * @param basis Basis object to initialize
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 */
void gkyl_cart_modal_gkhybrid(struct gkyl_basis *basis, int cdim, int vdim);
void gkyl_cart_modal_gkhybrid_cu_dev(struct gkyl_basis *basis, int cdim, int vdim);

/**
 * Create new hybrid basis for use in gyrokinetics p=1
 * simulations. These basis have the v_par^2 monomial and its tensor
 * product with other monomials included. 
 * This basis needs to be deallocated with free/release methods.
 *
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 * @return new basis struct.
 */
struct gkyl_basis *gkyl_cart_modal_gkhybrid_new(int cdim, int vdim);
struct gkyl_basis *gkyl_cart_modal_gkhybrid_cu_dev_new(int cdim, int vdim);

/**
 * Assign object members in hybrid basis for use in gyrokinetics p=1
 * velocity space. These basis have the v_par^2 monomial and its tensor
 * product with mu monomials (for vdim=2). 
 *
 * @param basis Basis object to initialize
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 */
void gkyl_cart_modal_gkhybrid_vel(struct gkyl_basis *basis, int vdim);
void gkyl_cart_modal_gkhybrid_vel_cu_dev(struct gkyl_basis *basis, int vdim);

/**
 * Create new hybrid basis for use in gyrokinetics p=1 velocity space.
 * These basis have the v_par^2 monomial and its tensor
 * product with mu monomials (for vdim=2). 
 * This basis needs to be deallocated with free/release methods.
 *
 * @param cdim dimension of configuration space.
 * @param vdim dimension of velocity space.
 * @return new basis struct.
 */
struct gkyl_basis *gkyl_cart_modal_gkhybrid_vel_new(int vdim);
struct gkyl_basis *gkyl_cart_modal_gkhybrid_vel_cu_dev_new(int vdim);

/**
 * Get the dimensionality of a basis (for opaque pointers).
 *
 * @param basis Basis object. 
 * @return Dimensionality of the basis.
 */
unsigned gkyl_cart_modal_basis_get_ndim(const struct gkyl_basis *basis);

/**
 * Get the polynomial order of a basis (for opaque pointers).
 *
 * @param basis Basis object. 
 * @return Polynomial order of the basis.
 */
unsigned gkyl_cart_modal_basis_get_poly_order(const struct gkyl_basis *basis);

/**
 * Get the num_basis of a basis (for opaque pointers).
 *
 * @param basis Basis object. 
 * @return Number of basis monomials.
 */
unsigned gkyl_cart_modal_basis_get_num_basis(const struct gkyl_basis *basis);

/**
 * Get the type of a basis (for opaque pointers).
 *
 * @param basis Basis object. 
 * @return Type of the basis.
 */
enum gkyl_basis_type gkyl_cart_modal_basis_get_type(const struct gkyl_basis *basis);

/**
 * Basis type to use when selecting the kernel tables of a phase-space
 * updater from a (configuration basis, phase basis) pair. Kernel tables are
 * keyed on the configuration-space basis type, and the p=1 hybrid phase bases
 * (p=1 in configuration space, p=2 in velocity space) store their kernels in
 * the p=1 slots: the tensor hybrid in the tensor tables, the Serendipity
 * hybrid in the Serendipity tables. A hybrid phase basis therefore selects
 * its tables regardless of how the configuration basis is typed (Serendipity
 * p=1 and tensor p=1 are the same functions), so callers may pair a tensor
 * hybrid distribution with a Serendipity-typed p=1 configuration basis (e.g.
 * the gyrokinetic app's basis for kinetic neutrals).
 *
 * @param conf_basis Configuration-space basis.
 * @param phase_basis Phase-space basis.
 * @return Basis type to dispatch kernel tables on.
 */
GKYL_CU_DH static inline enum gkyl_basis_type
gkyl_basis_phase_kernel_type(
  const struct gkyl_basis *conf_basis, const struct gkyl_basis *phase_basis
)
{
  if (phase_basis->b_type == GKYL_BASIS_MODAL_TENSOR_HYBRID) {
    return GKYL_BASIS_MODAL_TENSOR;
  }
  if (phase_basis->b_type == GKYL_BASIS_MODAL_SER_HYBRID) {
    return GKYL_BASIS_MODAL_SERENDIPITY;
  }
  // The p=1 phase-space kernels are hybrid kernels: a p=1 phase basis with velocity
  // directions must be one of the hybrids, never a pure p=1 basis.
  assert(!(phase_basis->poly_order == 1 && phase_basis->ndim > conf_basis->ndim));
  return conf_basis->b_type;
}

/**
 * Number of Gauss-Legendre points per direction for projecting a function
 * onto this basis by quadrature. This is poly_order + 1, except for the
 * hybrid bases: they report poly_order = 1 but are p=2 in their velocity
 * directions, and the 2-point nodes are the roots of P_2, so 2 points would
 * zero every p=2 velocity coefficient. Hybrid bases use 3 points.
 *
 * @param basis Basis to project onto.
 * @return Number of quadrature points per direction.
 */
GKYL_CU_DH static inline int
gkyl_basis_proj_num_quad(const struct gkyl_basis *basis)
{
  switch (basis->b_type) {
    case GKYL_BASIS_MODAL_TENSOR_HYBRID:
    case GKYL_BASIS_MODAL_SER_HYBRID:
    case GKYL_BASIS_MODAL_GKHYBRID:
    case GKYL_BASIS_MODAL_GKHYBRID_VEL:
      return 3;
    default:
      return basis->poly_order + 1;
  }
}

/**
 * Free the memory associated with basis objects
 * created with _new methods above.
 *
 * @param basis Basis object to free.
 */
void gkyl_cart_modal_basis_release(struct gkyl_basis *basis);
void gkyl_cart_modal_basis_release_cu(struct gkyl_basis *basis);
