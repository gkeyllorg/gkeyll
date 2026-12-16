#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_calc_fluid_vars_priv.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_util.h>

gkyl_dg_calc_fluid_vars *
gkyl_dg_calc_fluid_vars_inew(const struct gkyl_dg_calc_fluid_vars_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_fluid_vars_cu_dev_inew(inp);
  }
#endif
  gkyl_dg_calc_fluid_vars *up = gkyl_malloc(sizeof(gkyl_dg_calc_fluid_vars));

  up->eqn_type = inp->wv_eqn->type;
  assert(up->eqn_type == GKYL_EQN_EULER || up->eqn_type == GKYL_EQN_ISO_EULER);
  up->geom = gkyl_wave_geom_acquire(inp->geom);
  up->param = up->eqn_type == GKYL_EQN_EULER ? gkyl_wv_euler_gas_gamma(inp->wv_eqn) :
                                               gkyl_wv_iso_euler_vt(inp->wv_eqn);

  const struct gkyl_basis *cbasis = inp->cbasis;
  int nc = cbasis->num_basis;
  int cdim = cbasis->ndim;
  assert(cbasis->poly_order == 1);
  assert(
    cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  up->cdim = cdim;
  up->num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    up->num_nodes *= cbasis->poly_order + 1;
  }
  up->num_equations = inp->wv_eqn->num_equations;
  assert(up->num_nodes == nc);

  fluid_vars_set_kernels(up, cdim);
  assert(5 * nc <= DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP);

  // Grid mapped by mapc2p: the records have the nodes of the updater, in every cell.
  up->records = 0;
  up->vol_map = 0;
  up->phys = 0;
  up->face_frame = up->metric_vol = 0;
  up->num_surf_nodes = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up->axis[e] = inp->axis[e];
  }
  if (inp->records) {
    assert(inp->records->is_mapped && inp->records->num_vol_nodes == up->num_nodes);
    up->records = gkyl_dg_metric_records_acquire(inp->records);
    up->vol_map = inp->records->vol_map;
    up->face_frame = inp->records->face;
    up->metric_vol = inp->records->vol;
    up->num_surf_nodes = inp->records->num_surf_nodes;
    up->phys = gkyl_array_new(GKYL_DOUBLE, up->num_equations * nc, up->vol_map->size);
  }

  // Limiter factor for relationship between slopes and cell average differences
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  if (inp->limiter_fac == 0.0) {
    up->limiter_fac = 0.5773502691896258;
  } else {
    up->limiter_fac = inp->limiter_fac;
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_calc_fluid_vars_advance(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(u)) {
    return gkyl_dg_calc_fluid_vars_advance_cu(up, conf_range, fluid, u, p);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    fluid_vars_prim_cell(
      up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(u, loc), gkyl_array_fetch(p, loc)
    );
  }
}

void
gkyl_dg_calc_fluid_vars_limiter(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_fluid_vars_limiter_cu(up, conf_range, fluid);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    fluid_vars_limiter_cell(up, conf_range, iter.idx, fluid);
  }
}

void
gkyl_dg_calc_fluid_vars_limiter_mapped(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
)
{
  assert(up->records);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_fluid_vars_limiter_mapped_cu(up, conf_range, num_ghost, ghost, fluid);
  }
#endif
  // The physical state, in the cells of the limiter and their neighbors.
  int ext[GKYL_MAX_DIM];
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    ext[d] = 1;
  }
  struct gkyl_range ext_range;
  gkyl_range_extend(&ext_range, conf_range, ext, ext);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ext_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    fluid_vars_physical_cell(
      up, loc, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(up->phys, loc)
    );
  }
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_advance(ghost[i], up->phys);
  }
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    fluid_vars_limiter_mapped_cell(up, conf_range, iter.idx, fluid);
  }
}

void
gkyl_dg_calc_fluid_integrated_vars(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u_i, const struct gkyl_array *p_ij,
  struct gkyl_array *fluid_int_vars
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid_int_vars)) {
    return gkyl_dg_calc_fluid_integrated_vars_cu(up, conf_range, fluid, u_i, p_ij, fluid_int_vars);
  }
#endif

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);

    const double *fluid_d = gkyl_array_cfetch(fluid, loc);
    const double *u_i_d = gkyl_array_cfetch(u_i, loc);
    const double *p_ij_d = gkyl_array_cfetch(p_ij, loc);

    double *fluid_int_vars_d = gkyl_array_fetch(fluid_int_vars, loc);
    up->fluid_int(fluid_d, u_i_d, p_ij_d, fluid_int_vars_d);
  }
}

void
gkyl_dg_calc_fluid_vars_source(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_fluid_vars_source_cu(up, conf_range, app_accel, fluid, rhs);
  }
#endif

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);

    const double *app_accel_d = gkyl_array_cfetch(app_accel, loc);
    const double *fluid_d = gkyl_array_cfetch(fluid, loc);

    double *rhs_d = gkyl_array_fetch(rhs, loc);
    up->fluid_source(app_accel_d, fluid_d, rhs_d);
  }
}

void
gkyl_dg_calc_fluid_vars_em_source(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_fluid_vars_em_source_cu(
      up, conf_range, qmem, omega_p_sq, fluid, cflrate, rhs
    );
  }
#endif

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);

    const double *qmem_d = gkyl_array_cfetch(qmem, loc);
    const double *omega_p_sq_d = gkyl_array_cfetch(omega_p_sq, loc);
    const double *fluid_d = gkyl_array_cfetch(fluid, loc);

    double *cflrate_d = gkyl_array_fetch(cflrate, loc);
    double *rhs_d = gkyl_array_fetch(rhs, loc);
    // The step resolves the faster of the hyperbolic terms and the source.
    double rate = up->fluid_em_source(qmem_d, omega_p_sq_d, fluid_d, rhs_d);
    cflrate_d[0] = fmax(cflrate_d[0], rate);
  }
}

void
gkyl_dg_calc_fluid_vars_positivity(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_fluid_vars_positivity_cu(up, conf_range, eps, fluid);
  }
#endif

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    up->fluid_positivity(eps, gkyl_array_fetch(fluid, loc));
  }
}

void
gkyl_dg_calc_fluid_vars_positivity_chart(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
  assert(up->records);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_fluid_vars_positivity_chart_cu(up, conf_range, eps, fluid);
  }
#endif

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    fluid_vars_chart_positivity_cell(up, conf_range, iter.idx, eps, fluid);
  }
}

void
gkyl_dg_calc_fluid_vars_advance_chart(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
)
{
  assert(up->records);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(u)) {
    return gkyl_dg_calc_fluid_vars_advance_chart_cu(up, conf_range, fluid, u, p);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    fluid_vars_prim_chart_cell(
      up, loc, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(u, loc), gkyl_array_fetch(p, loc)
    );
  }
}

void
gkyl_dg_calc_fluid_vars_physical(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *phys
)
{
  assert(up->records);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(phys)) {
    return gkyl_dg_calc_fluid_vars_physical_cu(up, conf_range, fluid, phys);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    fluid_vars_physical_cell(up, loc, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(phys, loc));
  }
}

void
gkyl_dg_calc_fluid_vars_limiter_chart(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
)
{
  assert(up->records);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_fluid_vars_limiter_chart_cu(up, conf_range, num_ghost, ghost, fluid);
  }
#endif
  // The physical state with the momentum in its orthonormal components, in the cells of the
  // limiter and their neighbors.
  int ext[GKYL_MAX_DIM];
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    ext[d] = 1;
  }
  struct gkyl_range ext_range;
  gkyl_range_extend(&ext_range, conf_range, ext, ext);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ext_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    fluid_vars_physical_chart_cell(
      up, loc, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(up->phys, loc)
    );
  }
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_advance(ghost[i], up->phys);
  }
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    fluid_vars_limiter_chart_cell(up, conf_range, iter.idx, fluid);
  }
}

void
gkyl_dg_calc_fluid_vars_release(gkyl_dg_calc_fluid_vars *up)
{
  gkyl_wave_geom_release(up->geom);
  if (up->records) {
    gkyl_array_release(up->phys);
    gkyl_dg_metric_records_release(up->records);
  }

  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }

  gkyl_free(up);
}
