#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_fem_poisson_perp_floating.h>
#include <gkyl_fem_poisson_perp_floating_priv.h>
#include <gkyl_mat.h>

#include <assert.h>
#include <string.h>

static inline struct gkyl_array *
mkarr(bool use_gpu, long ncomp, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// Reduce the first num local integrals in up->red over ranks into host memory.
static void
fem_poisson_perp_floating_reduce(struct gkyl_fem_poisson_perp_floating *up, int num, double *out)
{
  gkyl_comm_allreduce(up->comm, GKYL_DOUBLE, GKYL_SUM, num, up->red, up->red_global);
  if (up->use_gpu) {
    gkyl_cu_memcpy(out, up->red_global, sizeof(double[num]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(out, up->red_global, sizeof(double[num]));
  }
}

// a(f,f) = int epsilon |grad_perp f|^2 over the global domain.
static double
fem_poisson_perp_floating_form(
  struct gkyl_fem_poisson_perp_floating *up, const struct gkyl_array *fin
)
{
  gkyl_array_integrate_advance(
    up->integ_form, fin, 1.0, up->epsilon, &up->local, &up->local, up->red
  );
  double form[1];
  fem_poisson_perp_floating_reduce(up, 1, form);
  return form[0];
}

// a(f,g) from the polarization identity, given a(f,f) and a(g,g).
static double
fem_poisson_perp_floating_cross_form(
  struct gkyl_fem_poisson_perp_floating *up, const struct gkyl_array *fin, double form_f,
  const struct gkyl_array *gin, double form_g
)
{
  gkyl_array_set(up->buffer, 1.0, fin);
  gkyl_array_accumulate(up->buffer, 1.0, gin);
  return 0.5 * (fem_poisson_perp_floating_form(up, up->buffer) - form_f - form_g);
}

struct gkyl_fem_poisson_perp_floating *
gkyl_fem_poisson_perp_floating_inew(const struct gkyl_fem_poisson_perp_floating_inp *inp)
{
  struct gkyl_fem_poisson_perp_floating *up = gkyl_malloc(sizeof(*up));

  bool use_gpu = inp->use_gpu;
  up->basis = inp->basis;
  up->local = *inp->local;
  up->comm = inp->comm;
  up->use_gpu = use_gpu;
  up->epsilon = gkyl_array_acquire(inp->epsilon);

  int num_lines = inp->bias_line_list ? inp->bias_line_list->num_bias_line : 0;
  assert(!inp->float_lower_x || inp->bcs->lo_type[0] == GKYL_POISSON_DIRICHLET);
  assert(!inp->float_bias_lines || num_lines > 0);
  // The floating potentials are defined relative to a fixed one; without it the capacitance
  // matrix is singular.
  bool has_fixed = num_lines > 0 && !inp->float_bias_lines;
  for (int d = 0; d < inp->grid->ndim - 1; d++) {
    assert(inp->bcs->lo_type[d] != GKYL_POISSON_NEUMANN || inp->bcs->lo_value[d].v[0] == 0.0);
    assert(inp->bcs->up_type[d] != GKYL_POISSON_NEUMANN || inp->bcs->up_value[d].v[0] == 0.0);
    has_fixed = has_fixed || inp->bcs->up_type[d] == GKYL_POISSON_DIRICHLET ||
                (inp->bcs->lo_type[d] == GKYL_POISSON_DIRICHLET && !(d == 0 && inp->float_lower_x));
  }
  assert(has_fixed);

  int nb = up->basis.num_basis;
  long vol = inp->local_ext->volume;
  up->buffer = mkarr(use_gpu, nb, vol);
  up->integ =
    gkyl_array_integrate_new(inp->grid, &up->basis, 1, GKYL_ARRAY_INTEGRATE_OP_NONE, use_gpu);
  up->integ_form = gkyl_array_integrate_new(
    inp->grid, &up->basis, 1, GKYL_ARRAY_INTEGRATE_OP_EPS_GRADPERP_SQ, use_gpu
  );
  up->red = gkyl_calloc_hodev(use_gpu, GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS, sizeof(double));
  up->red_global =
    gkyl_calloc_hodev(use_gpu, GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS, sizeof(double));

  // Is each floating set the biased lines (or the lower-x boundary)?
  bool is_lines[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS];
  up->num_sets = 0;
  if (inp->float_lower_x) {
    is_lines[up->num_sets++] = false;
  }
  if (inp->float_bias_lines) {
    is_lines[up->num_sets++] = true;
  }
  assert(up->num_sets > 0);

  // Solver with the floating sets grounded. The solver copies the BCs and biased lines.
  struct gkyl_poisson_bc bcs = *inp->bcs;
  struct gkyl_poisson_bias_line *lines =
    gkyl_malloc(sizeof(struct gkyl_poisson_bias_line[GKYL_MAX2(1, num_lines)]));
  struct gkyl_poisson_bias_line_list line_list = {.num_bias_line = num_lines, .bl = lines};
  for (int i = 0; i < num_lines; i++) {
    lines[i] = inp->bias_line_list->bl[i];
    if (inp->float_bias_lines) {
      lines[i].val = 0.0;
    }
  }
  if (inp->float_lower_x) {
    bcs.lo_value[0].v[0] = 0.0;
  }
  up->poisson = gkyl_fem_poisson_perp_new(
    &up->local, inp->grid, up->basis, &bcs, num_lines ? &line_list : NULL, inp->epsilon, NULL,
    use_gpu
  );

  // Grounded solution with zero rhs, i.e. the response to the remaining boundary and bias values.
  struct gkyl_array *rho_zero = mkarr(use_gpu, nb, vol);
  struct gkyl_array *phi_zero = mkarr(use_gpu, nb, vol);
  gkyl_array_clear(rho_zero, 0.0);
  gkyl_fem_poisson_perp_set_rhs(up->poisson, rho_zero);
  gkyl_fem_poisson_perp_solve(up->poisson, phi_zero);
  double form_zero = fem_poisson_perp_floating_form(up, phi_zero);

  // Response to a unit potential on each floating set, with all other values zero.
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    for (int i = 0; i < 3; i++) {
      bcs.lo_value[d].v[i] = 0.0;
      bcs.up_value[d].v[i] = 0.0;
    }
  }
  double form[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS];
  struct gkyl_mat *cap = gkyl_mat_new(up->num_sets, up->num_sets, 0.0);
  for (int k = 0; k < up->num_sets; k++) {
    bcs.lo_value[0].v[0] = is_lines[k] ? 0.0 : 1.0;
    for (int i = 0; i < num_lines; i++) {
      lines[i].val = is_lines[k] ? 1.0 : 0.0;
    }
    struct gkyl_fem_poisson_perp *poisson_unit = gkyl_fem_poisson_perp_new(
      &up->local, inp->grid, up->basis, &bcs, num_lines ? &line_list : NULL, inp->epsilon, NULL,
      use_gpu
    );
    up->response[k] = mkarr(use_gpu, nb, vol);
    gkyl_fem_poisson_perp_set_rhs(poisson_unit, rho_zero);
    gkyl_fem_poisson_perp_solve(poisson_unit, up->response[k]);
    gkyl_fem_poisson_perp_release(poisson_unit);

    // Capacitance matrix a(psi_k,psi_l) and offset a(psi_k,phi_0).
    form[k] = fem_poisson_perp_floating_form(up, up->response[k]);
    gkyl_mat_set(cap, k, k, form[k]);
    for (int l = 0; l < k; l++) {
      double cross = fem_poisson_perp_floating_cross_form(
        up, up->response[k], form[k], up->response[l], form[l]
      );
      gkyl_mat_set(cap, k, l, cross);
      gkyl_mat_set(cap, l, k, cross);
    }
    up->offset[k] =
      fem_poisson_perp_floating_cross_form(up, up->response[k], form[k], phi_zero, form_zero);
    up->potential[k] = 0.0;
  }

  // Invert the capacitance matrix once. It is singular if a floating set is not connected
  // to a fixed potential.
  struct gkyl_mat *cap_inv = gkyl_mat_diag(gkyl_mat_new(up->num_sets, up->num_sets, 0.0), 1.0);
  long ipiv[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS];
  bool status = gkyl_mat_linsolve_lu(cap, cap_inv, ipiv);
  assert(status);
  for (int k = 0; k < up->num_sets; k++) {
    for (int l = 0; l < up->num_sets; l++) {
      up->cap_inv[k][l] = gkyl_mat_get(cap_inv, k, l);
    }
  }

  gkyl_mat_release(cap);
  gkyl_mat_release(cap_inv);
  gkyl_array_release(rho_zero);
  gkyl_array_release(phi_zero);
  gkyl_free(lines);

  return up;
}

void
gkyl_fem_poisson_perp_floating_advance(
  struct gkyl_fem_poisson_perp_floating *up, struct gkyl_array *rho, struct gkyl_array *phi
)
{
  // Solve with the floating sets grounded.
  gkyl_fem_poisson_perp_set_rhs(up->poisson, rho);
  gkyl_fem_poisson_perp_solve(up->poisson, phi);

  // Charge each grounded set draws, int rho psi_k - a(psi_k,phi_0).
  for (int k = 0; k < up->num_sets; k++) {
    gkyl_dg_mul_op_range(&up->basis, 0, up->buffer, 0, rho, 0, up->response[k], &up->local);
    gkyl_array_integrate_advance(up->integ, up->buffer, 1.0, NULL, &up->local, NULL, up->red + k);
  }
  double charge[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS];
  fem_poisson_perp_floating_reduce(up, up->num_sets, charge);

  // Potentials that leave no net charge on the floating sets.
  for (int k = 0; k < up->num_sets; k++) {
    up->potential[k] = 0.0;
    for (int l = 0; l < up->num_sets; l++) {
      up->potential[k] += up->cap_inv[k][l] * (charge[l] - up->offset[l]);
    }
  }
}

void
gkyl_fem_poisson_perp_floating_accumulate(
  const struct gkyl_fem_poisson_perp_floating *up, struct gkyl_array *phi
)
{
  for (int k = 0; k < up->num_sets; k++) {
    gkyl_array_accumulate_range(phi, up->potential[k], up->response[k], &up->local);
  }
}

int
gkyl_fem_poisson_perp_floating_num_sets(const struct gkyl_fem_poisson_perp_floating *up)
{
  return up->num_sets;
}

const double *
gkyl_fem_poisson_perp_floating_potentials(const struct gkyl_fem_poisson_perp_floating *up)
{
  return up->potential;
}

const struct gkyl_array *
gkyl_fem_poisson_perp_floating_response(const struct gkyl_fem_poisson_perp_floating *up, int set)
{
  return up->response[set];
}

void
gkyl_fem_poisson_perp_floating_release(struct gkyl_fem_poisson_perp_floating *up)
{
  gkyl_array_release(up->epsilon);
  gkyl_fem_poisson_perp_release(up->poisson);
  for (int k = 0; k < up->num_sets; k++) {
    gkyl_array_release(up->response[k]);
  }
  gkyl_array_release(up->buffer);
  gkyl_array_integrate_release(up->integ);
  gkyl_array_integrate_release(up->integ_form);
  gkyl_free_hodev(up->use_gpu, up->red);
  gkyl_free_hodev(up->use_gpu, up->red_global);
  gkyl_free(up);
}
