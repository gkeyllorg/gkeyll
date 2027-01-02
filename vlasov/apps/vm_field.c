#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_bc_basic.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_priv.h>

#include <assert.h>
#include <float.h>
#include <time.h>

// The function 1, projected with the Jacobian of the map to give the projection of the Jacobian.
static void
vm_field_unit_func(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 1.0;
}

static bool
vm_field_is_fixed_func_bc(const struct vm_field *field, int d)
{
  return field->lower_bc[d] == GKYL_FIELD_FIXED_FUNC || field->upper_bc[d] == GKYL_FIELD_FIXED_FUNC;
}

static struct gkyl_array *
vm_field_get_fixed_func_bc_buffer(const struct vm_field *field, int d, enum gkyl_edge_loc edge)
{
  return edge == GKYL_LOWER_EDGE ? field->bc_buffer_lo_fixed[d] : field->bc_buffer_up_fixed[d];
}

void
vm_field_buffer_fixed_func_bc(gkyl_vlasov_app *app, struct vm_field *field)
{
  bool has_fixed_func_bc = false;
  for (int d = 0; d < app->cdim; ++d) {
    has_fixed_func_bc = has_fixed_func_bc || vm_field_is_fixed_func_bc(field, d);
  }

  if (!has_fixed_func_bc) {
    return;
  }

  for (int d = 0; d < app->cdim; ++d) {
    if (field->lower_bc[d] == GKYL_FIELD_FIXED_FUNC) {
      gkyl_array_copy_to_buffer(field->bc_buffer_lo_fixed[d]->data, field->em, &app->lower_ghost[d]);
    }

    if (field->upper_bc[d] == GKYL_FIELD_FIXED_FUNC) {
      gkyl_array_copy_to_buffer(field->bc_buffer_up_fixed[d]->data, field->em, &app->upper_ghost[d]);
    }
  }
}

void
vm_field_maxwell_rhs(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  // Face fluxes from em (its ghost cells set) and their CFL rate, then the volume and surface
  // terms. On the grid mapped by mapc2p both read the fields without the Jacobian of the map.
  const struct gkyl_array *em_flux = em;
  if (field->is_mapped) {
    gkyl_dg_maxwell_divide_map_jac(
      &app->basis, &app->local_ext, field->node_geom, em, field->em_no_J
    );
    em_flux = field->em_no_J;
  }
  gkyl_dg_conf_flux_surf_advance(
    field->calc_flux_surf, &app->local, em_flux, field->rate_surf, field->cflrate,
    field->conf_flux_surf
  );
  gkyl_hyper_dg_advance(field->slvr, &app->local, em_flux, field->cflrate, rhs);
}

// The field direction on the exterior side of the lower (edge = 0) or upper (edge = 1) edge of
// direction dir, by the boundary condition of the field there, on the edges of the domain this
// rank holds: the image of the evolved field in a conducting or symmetry wall; the boundary cell
// repeated at a copy edge; the boundary cell on the edge at absorbing and open edges, through
// which the field continues; and the ghost cell at every other edge (a held field). A periodic or
// wedge direction has no exterior side.
static enum gkyl_dg_pkpm_bvar_edge
vm_field_bvar_edge(const struct gkyl_vlasov_app *app, int dir, int edge)
{
  for (int p = 0; p < app->num_periodic_dir; ++p) {
    if (app->periodic_dirs[p] == dir) {
      return GKYL_DG_PKPM_BVAR_EDGE_NONE;
    }
  }
  bool holds_edge = edge == 0 ? app->local.lower[dir] == app->global.lower[dir] :
                                app->local.upper[dir] == app->global.upper[dir];
  enum gkyl_field_bc_type bc = app->field_bc[dir][edge];
  if (!holds_edge || bc == GKYL_FIELD_WEDGE) {
    return GKYL_DG_PKPM_BVAR_EDGE_NONE;
  }
  switch (bc) {
    case GKYL_FIELD_PEC_WALL:
      return GKYL_DG_PKPM_BVAR_EDGE_PEC_WALL;
    case GKYL_FIELD_SYM_WALL:
      return GKYL_DG_PKPM_BVAR_EDGE_SYM_WALL;
    case GKYL_FIELD_COPY:
      return GKYL_DG_PKPM_BVAR_EDGE_COPY;
    case GKYL_FIELD_ABSORB:
    case GKYL_FIELD_OPEN:
    case GKYL_FIELD_OPEN_RELAX:
      return GKYL_DG_PKPM_BVAR_EDGE_SKIN;
    default:
      return GKYL_DG_PKPM_BVAR_EDGE_GHOST;
  }
}

// Is the BC an open one (an upwind flux with the incoming waves of a held field)?
static bool
vm_field_bc_is_open(enum gkyl_field_bc_type bc)
{
  return bc == GKYL_FIELD_OPEN || bc == GKYL_FIELD_OPEN_RELAX;
}

// The conducting and symmetry walls of the GR field mirror the components of D and B normal and
// tangent to the wall, the boundary condition of a wall at rest in the coordinates where the shift
// and the other directions are tangent to the wall (vm_geom_wall_mixing).
static void
vm_field_check_gr_walls(const struct gkyl_vlasov_app *app, const struct vm_field *f)
{
  struct gkyl_vlasov_chart_geom_ctx geom_ctx = {.chart_ctx = app->vm_geom->chart_ctx, .vdim = 3};
  for (int d = 0; d < app->cdim; ++d) {
    enum gkyl_field_bc_type bc[2] = {f->lower_bc[d], f->upper_bc[d]};
    for (int e = 0; e < 2; ++e) {
      bool is_wall = bc[e] == GKYL_FIELD_PEC_WALL || bc[e] == GKYL_FIELD_SYM_WALL;
      if (is_wall && vm_geom_wall_mixing(app, &geom_ctx, d, e) > 1.0e-8) {
        gkyl_exit("vm_field: GKYL_FIELD_PEC_WALL and GKYL_FIELD_SYM_WALL of the GR field are those "
                  "of a wall at rest in the coordinates only where the shift and the other "
                  "directions are tangent to the wall (deferred, not fundamental: outside a "
                  "horizon the wall moves in the frame of the normal observers, and its flux "
                  "carries that velocity).");
      }
    }
  }
}

// The same for the surface of the excised cells where it is a wall (bc_excision
// GKYL_FIELD_PEC_WALL or GKYL_FIELD_SYM_WALL): the faces between a live cell and an excised one.
static void
vm_field_check_gr_excision_walls(const struct gkyl_vlasov_app *app, const struct vm_field *f)
{
  bool is_wall = f->excision_bc == GKYL_FIELD_PEC_WALL || f->excision_bc == GKYL_FIELD_SYM_WALL;
  const struct gkyl_array *live = app->vm_geom->excision_live;
  if (!live || !is_wall) {
    return;
  }
  struct gkyl_vlasov_chart_geom_ctx geom_ctx = {.chart_ctx = app->vm_geom->chart_ctx, .vdim = 3};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    for (int d = 0; d < app->cdim; ++d) {
      if (iter.idx[d] == app->local_ext.lower[d]) {
        continue;
      }
      int idx_l[GKYL_MAX_DIM];
      gkyl_copy_int_arr(app->cdim, iter.idx, idx_l);
      idx_l[d] -= 1;
      const double *live_c = gkyl_array_cfetch(live, gkyl_range_idx(&app->local_ext, iter.idx));
      const double *live_l = gkyl_array_cfetch(live, gkyl_range_idx(&app->local_ext, idx_l));
      if (live_c[0] == live_l[0]) {
        continue;
      }
      // The center of the lower face of the cell.
      double xc[3] = {0.0}, xp[3] = {0.0};
      gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
      xc[d] -= 0.5 * app->grid.dx[d];
      vm_pos_c2p(xc, xp, app->pos_map);
      if (gkyl_vlasov_chart_geom_wall_mixing(&geom_ctx, d, 0.0, xp) > 1.0e-8) {
        gkyl_exit("vm_field: GKYL_FIELD_PEC_WALL and GKYL_FIELD_SYM_WALL on the surface of the "
                  "excised cells (bc_excision) of the GR field are those of a wall at rest in "
                  "the coordinates only where the shift and the other directions are tangent to "
                  "its faces (deferred, not fundamental: outside a horizon the wall moves in the "
                  "frame of the normal observers, and its flux carries that velocity).");
      }
    }
  }
}

// initialize field object
// The Maxwell field on the grid mapped by mapc2p: the standard field (E_B) without species or with
// fluid species, with perfect electrical conductor or symmetry walls or absorbing edges on the
// edges that are not periodic, or wedge edges (both edges of a direction). A periodic direction
// needs a map that repeats up to a translation over the period, a direction with wedge edges one
// that repeats up to a rotation over its extent: the geometry of the ghost cells is that of the
// map beyond the domain.
static void
vm_field_check_mapped(
  const struct gkyl_vm *vm, const struct gkyl_vlasov_app *app, const struct vm_field *f
)
{
  if (f->field_id != GKYL_FIELD_E_B) {
    gkyl_exit("vm_field: the mapping mapc2p takes the standard Maxwell field (E_B).");
  }
  // Deferred, not fundamental: the kinetic species of the mapping mapc2p (the canonical
  // Poisson-bracket models) carry no current of the Maxwell field.
  for (int i = 0; i < vm->num_species; ++i) {
    if (vm->species[i].type != GKYL_SPECIES_FLUID) {
      gkyl_exit("vm_field: the mapping mapc2p takes the Maxwell field with fluid species only.");
    }
  }
  if (!app->pos_map->is_identity) {
    gkyl_exit("vm_field: the mapping mapc2p does not take a position map.");
  }
  if (f->info.limit_em || f->info.ext_em || f->info.app_current || f->info.sigma ||
      f->info.use_ghost_current) {
    gkyl_exit("vm_field: the mapping mapc2p does not take the limiter of the fields (limit_em), "
              "external fields, applied currents, a resistive layer or ghost currents.");
  }
  int cdim = app->cdim;
  for (int d = 0; d < cdim; ++d) {
    const enum gkyl_field_bc_type *bc = app->field_bc[d];
    bool is_periodic = false;
    for (int i = 0; i < app->num_periodic_dir; ++i) {
      is_periodic = is_periodic || app->periodic_dirs[i] == d;
    }
    bool is_wedge = bc[0] == GKYL_FIELD_WEDGE || bc[1] == GKYL_FIELD_WEDGE;
    for (int e = 0; e < 2; ++e) {
      bool is_wall = bc[e] == GKYL_FIELD_PEC_WALL || bc[e] == GKYL_FIELD_SYM_WALL;
      if (!is_periodic && !is_wall && bc[e] != GKYL_FIELD_ABSORB && bc[e] != GKYL_FIELD_WEDGE) {
        gkyl_exit("vm_field: with the mapping mapc2p the physical edges take "
                  "GKYL_FIELD_PEC_WALL, GKYL_FIELD_SYM_WALL or GKYL_FIELD_ABSORB, and the other "
                  "edges are periodic or wedge edges (GKYL_TOPOLOGY_WEDGE).");
      }
    }
    double rot[3][3];
    if (!is_periodic && is_wedge &&
        (bc[0] != bc[1] || !vlasov_mapc2p_wedge_rotation(app, d, rot))) {
      gkyl_exit("vm_field: wedge edges (GKYL_TOPOLOGY_WEDGE) are the two edges of a direction "
                "over whose extent the mapping mapc2p repeats up to a rotation.");
    }
    if (is_periodic && !vlasov_mapc2p_is_periodic(app, d)) {
      gkyl_exit("vm_field: with the mapping mapc2p a periodic direction needs a map that repeats "
                "up to a translation over the period.");
    }
  }
}

// Fields D^i and B^i of the stationary state of the field, as an init function gives them, with
// zero correction potentials.
static void
vm_field_stationary_eval(double t, const double *xn, double *fout, void *ctx)
{
  gkyl_gr_stationary_eval_field(t, xn, fout, ctx);
  fout[6] = 0.0;
  fout[7] = 0.0;
}

// Stationary state of the general relativistic field as its initial condition.
static void
vm_field_stationary_init(struct gkyl_vlasov_app *app, struct vm_field *f)
{
  if (f->info.field_id != GKYL_FIELD_GR_D_B || !app->vm_geom->spacetime) {
    gkyl_exit("vm_field: a stationary state (GKYL_PROJ_GR_STATIONARY) is the initial condition "
              "of the general relativistic field (GKYL_FIELD_GR_D_B) on a spacetime.");
  }
  // Deferred, not fundamental: the electric field of a state is that of the frame that does not
  // rotate.
  if (app->vm_geom->chart_ctx.frame_rotation != 0.0) {
    gkyl_exit("vm_field: a stationary state (GKYL_PROJ_GR_STATIONARY) does not take a rotating "
              "frame.");
  }
  struct gkyl_gr_stationary_inp inp = f->info.stationary;
  inp.chart_ctx = app->vm_geom->chart_ctx;
  f->stationary = gkyl_gr_stationary_new(&inp);
  f->info.init = vm_field_stationary_eval;
  f->info.ctx = f->stationary;
}

struct vm_field *
vm_field_new(struct gkyl_vm *vm, struct gkyl_vlasov_app *app)
{
  struct vm_field *f = gkyl_malloc(sizeof(struct vm_field));

  f->info = vm->field;
  f->stationary = 0;
  if (f->info.proj_id == GKYL_PROJ_GR_STATIONARY) {
    vm_field_stationary_init(app, f);
  }
  // The boundary conditions of every edge, those the topology sets included.
  struct gkyl_vlasov_field_bcs *bcs[3] = {&f->info.bcx, &f->info.bcy, &f->info.bcz};
  for (int d = 0; d < app->cdim; ++d) {
    bcs[d]->lower.type = app->field_bc[d][0];
    bcs[d]->upper.type = app->field_bc[d][1];
  }
  f->field_id = f->info.field_id;
  for (int d = 0; d < 3; ++d) {
    f->bc_buffer_lo_fixed[d] = f->bc_buffer_up_fixed[d] = 0;
  }
  f->em_open_held = 0;

  // A PKPM species takes the magnetic unit vector b = B/|B|, its gradient and d_t B/|B| of the
  // stage from the field, and reads the physical fields of the stage in em_no_J.
  f->has_bvar = false;
  for (int i = 0; i < vm->num_species; ++i) {
    f->has_bvar = f->has_bvar || vm->species[i].type == GKYL_SPECIES_PKPM;
  }
  if (f->has_bvar && f->field_id != GKYL_FIELD_E_B) {
    gkyl_exit("vm_field: a PKPM species needs the standard Maxwell field (E_B).");
  }

  // Standard E_B Maxwell on a non-identity position map evolves the J-weighted
  // fields J*E, J*B (so the mapped curl kernels and the J-weighted current are
  // consistent) and keeps the physical E, B in em_no_J for the Lorentz force and
  // I/O; with PKPM species it does so on every map (J = 1 on the identity). The GR
  // path uses the same em_no_J array (un-weighted by det_h instead).
  f->weight_by_pos_jacob = (f->field_id == GKYL_FIELD_E_B) &&
                           (!app->pos_map->is_identity || f->has_bvar);
  f->is_mapped = app->has_mapc2p;
  if (f->field_id == GKYL_FIELD_GR_D_B) {
    // Geometry of GR-Maxwell, owned by the app.
    f->geom = app->vm_geom;
    f->em_no_J = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
    f->em_no_J_host = app->use_gpu ? mkarr(false, f->em_no_J->ncomp, f->em_no_J->size) :
                                     gkyl_array_acquire(f->em_no_J);
  } else if (f->weight_by_pos_jacob || f->is_mapped) {
    f->em_no_J = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
    f->em_no_J_host = app->use_gpu ? mkarr(false, f->em_no_J->ncomp, f->em_no_J->size) :
                                     gkyl_array_acquire(f->em_no_J);
  }

  // allocate EM arrays
  f->em = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
  f->em1 = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
  f->emnew = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);

  // Host EM array for  I/O.
  f->em_host = app->use_gpu ? mkarr(false, f->em->ncomp, f->em->size) : gkyl_array_acquire(f->em);

  f->em_energy = mkarr(app->use_gpu, 6, app->local_ext.volume);
  if (app->use_gpu) {
    f->em_energy_red = gkyl_cu_malloc(sizeof(double[6]));
  }

  f->integ_energy = gkyl_dynvec_new(GKYL_DOUBLE, 6);
  f->is_first_energy_write_call = true;

  // Resistive layer: E is damped at the rate sigma(x), sampled at the (p+1)^cdim Gauss-Legendre
  // points of each cell, explicitly on the stage right-hand side (vm_field_complete_update) or
  // exactly at each node of the source solve of the split (vm_fluid_em_coupling). B is not damped.
  // sigma multiplies the evolved (J-weighted on a mapped mesh) field, so it is sampled at physical
  // coordinates.
  int num_quad_tot = 1;
  for (int d = 0; d < app->cdim; ++d) {
    num_quad_tot *= app->poly_order + 1;
  }
  f->sigma = mkarr(app->use_gpu, num_quad_tot, app->local_ext.volume);
  gkyl_array_clear(f->sigma, 0.0);
  f->has_sigma = false;
  if (f->info.sigma) {
    f->has_sigma = true;
    f->sigma_slvr = gkyl_dg_calc_resistive_layer_inew(&(struct gkyl_dg_calc_resistive_layer_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .range = &app->local_ext,
      .eval = f->info.sigma,
      .ctx = f->info.sigma_ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
      .sigma = f->sigma,
      .use_gpu = app->use_gpu,
    });
  }
  // The largest rate of the layer on this rank, for the time-step of its explicit increment.
  f->sigma_max = 0.0;
  if (f->has_sigma) {
    double sigma_red_ho[num_quad_tot];
    if (app->use_gpu) {
      double *sigma_red = gkyl_cu_malloc(sizeof(double[num_quad_tot]));
      gkyl_array_reduce_range(sigma_red, f->sigma, GKYL_MAX, &app->local);
      gkyl_cu_memcpy(sigma_red_ho, sigma_red, sizeof(double[num_quad_tot]), GKYL_CU_MEMCPY_D2H);
      gkyl_cu_free(sigma_red);
    } else {
      gkyl_array_reduce_range(sigma_red_ho, f->sigma, GKYL_MAX, &app->local);
    }
    for (int q = 0; q < num_quad_tot; ++q) {
      f->sigma_max = fmax(f->sigma_max, sigma_red_ho[q]);
    }
  }

  // Initialize external EM fields (always used by implicit fluid sources, so always initialize)
  f->ext_em = mkarr(app->use_gpu, 6 * app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(f->ext_em, 0.0);
  f->has_ext_em = false;
  f->ext_em_evolve = false;
  // setup external electromagnetic field
  if (f->info.ext_em) {
    f->has_ext_em = true;
    if (f->info.ext_em_evolve) {
      f->ext_em_evolve = f->info.ext_em_evolve;
    }

    f->ext_em_host = app->use_gpu ? mkarr(false, f->ext_em->ncomp, f->ext_em->size) :
                                    gkyl_array_acquire(f->ext_em);
    // The external field enters the Lorentz force as a physical field, sampled at physical
    // coordinates.
    f->ext_em_proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->basis.poly_order + 1,
      .num_ret_vals = 6,
      .eval = f->info.ext_em,
      .ctx = f->info.ext_em_ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  }

  // No external potentials in Vlasov-Maxwell.
  f->has_ext_pot = f->ext_pot_evolve = false;

  // Initialize applied currents (always used by implicit fluid sources, so always initialize)
  f->app_current = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(f->app_current, 0.0);
  // app_current drives the J-weighted field equation and carries J; the implicit fluid-EM
  // coupling samples the physical current at the nodes of its solve (vm_fluid_em_coupling).
  f->has_app_current = false;
  f->app_current_evolve = false;
  // setup external currents
  if (f->info.app_current) {
    if (f->field_id == GKYL_FIELD_GR_D_B) {
      gkyl_exit("vm_field: applied currents are not supported with GR-Maxwell fields.");
    }
    f->has_app_current = true;
    if (f->info.app_current_evolve) {
      f->app_current_evolve = f->info.app_current_evolve;
    }

    // Separate host array (also on CPUs): it holds the physical applied current for I/O, while
    // app_current carries the conf-Jacobian weight on a mapped mesh.
    f->app_current_host = mkarr(false, f->app_current->ncomp, f->app_current->size);
    // Sampled at physical coordinates; vm_field_calc_app_current weights it by the conf
    // Jacobian when the field evolves J*E.
    f->app_current_proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->basis.poly_order + 1,
      .num_ret_vals = 3,
      .eval = f->info.app_current,
      .ctx = f->info.app_current_ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
  }

  // allocate cflrate (scalar array)
  f->cflrate = mkarr(app->use_gpu, 1, app->local_ext.volume);
  if (app->use_gpu) {
    f->omega_cfl = gkyl_cu_malloc(sizeof(double));
  } else {
    f->omega_cfl = gkyl_malloc(sizeof(double));
  }

  // equation object
  double c = 1.0;
  if (f->field_id == GKYL_FIELD_GR_D_B) {
    // Check that the speed of light is in natural units for GR.
    assert(fabs(f->info.epsilon0 * f->info.mu0 - 1.0) < 1e-12);
  } else {
    c = 1 / sqrt(f->info.epsilon0 * f->info.mu0);
  }
  double ef = f->info.elcErrorSpeedFactor, mf = f->info.mgnErrorSpeedFactor;
  double K_phi = f->info.K_phi, K_psi = f->info.K_psi;
  // Decay rate of psi: mgnErrorDampFactor per crossing of the smallest cell by the cleaning wave.
  double dx_min = DBL_MAX;
  for (int d = 0; d < app->cdim; ++d) {
    dx_min = fmin(dx_min, app->grid.dx[d]);
  }
  f->psi_damp_rate = f->info.mgnErrorDampFactor * mf * c / dx_min;
  f->psi_damp = 0;
  if (f->psi_damp_rate > 0.0) {
    f->psi_damp = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  }

  struct gkyl_dg_eqn *eqn;

  // The geometry of the grid mapped by mapc2p at the p + 2 Gauss-Legendre nodes per direction of
  // the solve (of the geometry of the app), with the curl form of J e^i in 3D on 4 Gauss-Lobatto nodes per direction: these
  // interpolate the derivatives of the cubic of the map exactly, so that the geometry of a map
  // moved rigidly (the ghost cells of a wedge edge) is the moved geometry, and the quadrature of
  // the solve stays exact for J e^i times the square of the fields at p = 1 and 2.
  f->dg_geom = 0;
  if (f->is_mapped) {
    vm_field_check_mapped(vm, app, f);
  }
  // Wedge edges exist on the mapping mapc2p only. The ghost cells of the edges this rank holds
  // take the periodic image with E and B rotated: the cells beyond the upper edge are those of
  // the lower edge rotated by the rotation of the map over the extent of the direction, the cells
  // beyond the lower edge those of the upper edge rotated by its transpose.
  f->num_wedge_dirs = 0;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    f->wedge_dirs[d] = 0;
    f->wedge_lo[d] = f->wedge_up[d] = 0;
  }
  for (int d = 0; d < app->cdim; ++d) {
    const enum gkyl_field_bc_type *bc = app->field_bc[d];
    bool is_periodic = false;
    for (int i = 0; i < app->num_periodic_dir; ++i) {
      is_periodic = is_periodic || app->periodic_dirs[i] == d;
    }
    bool is_wedge = !is_periodic && (bc[0] == GKYL_FIELD_WEDGE || bc[1] == GKYL_FIELD_WEDGE);
    if (is_wedge && !f->is_mapped) {
      gkyl_exit("vm_field: wedge edges (GKYL_TOPOLOGY_WEDGE) need the mapping mapc2p (the "
                "Maxwell field E_B without species).");
    }
    if (is_wedge) {
      f->wedge_dirs[f->num_wedge_dirs++] = d;
      double rot[3][3];
      vlasov_mapc2p_wedge_rotation(app, d, rot);
      struct gkyl_dg_bc_wedge_inp wedge_inp = {
        .num_comp = 8,
        .num_basis = app->basis.num_basis,
        .num_vec = 2,
        .vec_comp = {0, 3},
        .range_ext = &app->local_ext,
        .use_gpu = app->use_gpu,
      };
      if (app->local.upper[d] == app->global.upper[d]) {
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            wedge_inp.rot[r][c] = rot[r][c];
          }
        }
        wedge_inp.ghost_r = &app->upper_ghost[d];
        f->wedge_up[d] = gkyl_dg_bc_wedge_inew(&wedge_inp);
      }
      if (app->local.lower[d] == app->global.lower[d]) {
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            wedge_inp.rot[r][c] = rot[c][r];
          }
        }
        wedge_inp.ghost_r = &app->lower_ghost[d];
        f->wedge_lo[d] = gkyl_dg_bc_wedge_inew(&wedge_inp);
      }
    }
  }
  if (f->is_mapped) {
    f->dg_geom = vm_geom_dg_geom_acquire(app, app->poly_order + 2, 0, 4);
  }
  // The Jacobian of the state: on the mapping mapc2p the projection of the Jacobian of the map with
  // the quadrature of the geometry of the field, whose quotient is the argument of its fluxes
  // (gkyl_dg_maxwell_divide_map_jac), and its values at the p + 1 Gauss-Legendre nodes per
  // direction of the node operators (the fluid-field source solve); otherwise the values of the
  // Jacobian of the position map at those nodes.
  f->jacob = 0;
  if (f->is_mapped) {
    int num_nodes = (int)pow(app->poly_order + 1, app->cdim);
    struct gkyl_array *jacob_ho = mkarr(false, app->basis.num_basis, app->local_ext.volume);
    gkyl_dg_geom_proj_jac(
      f->dg_geom, &app->basis, &app->local_ext, 0.0, vm_field_unit_func, 0, 1, jacob_ho
    );
    f->jacob = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkyl_array_copy(f->jacob, jacob_ho);
    gkyl_array_release(jacob_ho);
    struct gkyl_array *jacob_nodes_ho = mkarr(false, num_nodes, app->local_ext.volume);
    gkyl_dg_geom_proj_jac_nodal(
      f->dg_geom, &app->basis, &app->local_ext, app->poly_order + 1, jacob_nodes_ho
    );
    f->jacob_nodes = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
    gkyl_array_copy(f->jacob_nodes, jacob_nodes_ho);
    gkyl_array_release(jacob_nodes_ho);
  } else {
    f->jacob_nodes = gkyl_array_acquire(app->pos_map->jacob_pos_gauss);
  }
  // Geometry at the nodes, of the geometry of the app: the metric of the spacetime (Minkowski for
  // the standard Maxwell field) on the mapping mapc2p, or at the physical positions of the position map, whose
  // Jacobian the kernels take themselves; with the frames of the cell centers for the limiter of
  // the field (limit_em).
  bool is_gr = f->field_id == GKYL_FIELD_GR_D_B;
  f->limit_em = f->info.limit_em == 0 ? false : true;
  // Deferred, not fundamental: the limiter of the field reads the neighbors of a cell, and does
  // not read the mask of the excised cells.
  if (f->limit_em && app->vm_geom->excision_mask) {
    gkyl_exit("vm_field: the limiter of the fields (limit_em) does not take excision "
              "(spacetime.use_excision).");
  }
  f->node_geom = vm_geom_node_geom_acquire(
    app,
    &(struct vm_geom_node_geom_inp){
      .nquad = f->is_mapped ? app->poly_order + 2 : app->poly_order + 1,
      .ncurl = 4,
      .use_map_geom = f->is_mapped,
      .metric_func = is_gr ? app->vm_geom->metric_func : 0,
      .metric_ctx = is_gr ? app->vm_geom->metric_ctx : 0,
      .mask = is_gr ? app->vm_geom->excision_geom_mask : 0,
      .with_center = f->limit_em,
    }
  );

  // Face fluxes of the solve, stored on the lower face of each cell, and the CFL rates of the
  // faces. The Riemann problem of each interface: the Roe flux with upwind_tau of the upwind
  // penalty or the Lax flux (rp_type; by default Roe for the standard Maxwell field and Lax for the
  // GR field).
  // Absorbing and open edges are upwind fluxes with an exterior state, and the theta poles of the
  // GR field fluxes with the reflected field, on the ranks that own the edge (their ghost cells
  // are filled by the BC updaters below for the operations that read them).
  f->rate_surf = mkarr(app->use_gpu, app->cdim, app->local_ext.volume);
  gkyl_array_clear(f->rate_surf, 0.0);
  enum gkyl_maxwell_frame_rp rp_type = f->info.rp_type;
  if (rp_type == GKYL_MAXWELL_FRAME_RP_DEFAULT) {
    rp_type = is_gr ? GKYL_MAXWELL_FRAME_RP_LAX : GKYL_MAXWELL_FRAME_RP_ROE;
  }
  // Boundary condition of the surface of the excised cells (a copy by default), a flux boundary
  // condition; with GKYL_FIELD_FIXED_FUNC the interface flux with the cells of the rim, which hold
  // the initial condition.
  f->excision_bc = f->info.bc_excision == GKYL_FIELD_BC_UNSET ? GKYL_FIELD_COPY :
                                                                f->info.bc_excision;
  enum gkyl_dg_maxwell_flux_bc excision_flux_bc = GKYL_DG_MAXWELL_FLUX_BC_NONE;
  if (app->vm_geom->excision_mask) {
    if (f->excision_bc == GKYL_FIELD_COPY) {
      excision_flux_bc = GKYL_DG_MAXWELL_FLUX_BC_COPY;
    } else if (f->excision_bc == GKYL_FIELD_ABSORB) {
      excision_flux_bc = GKYL_DG_MAXWELL_FLUX_BC_ABSORB;
    } else if (f->excision_bc == GKYL_FIELD_PEC_WALL) {
      excision_flux_bc = GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;
    } else if (f->excision_bc == GKYL_FIELD_SYM_WALL) {
      excision_flux_bc = GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;
    } else if (f->excision_bc != GKYL_FIELD_FIXED_FUNC) {
      gkyl_exit("vm_field: the surface of the excised cells (bc_excision) takes GKYL_FIELD_COPY, "
                "GKYL_FIELD_ABSORB, GKYL_FIELD_PEC_WALL, GKYL_FIELD_SYM_WALL or "
                "GKYL_FIELD_FIXED_FUNC.");
    }
    vm_field_check_gr_excision_walls(app, f);
  }
  // Input structure for building the dg eqn object, whose face-flux terms give those fluxes.
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &app->basis,
    .crange = &app->local,
    .jacob_pos =
      app->pos_map->jacob_pos, // position-map Jacobian for the mapped curl (identity => no effect)
    .node_geom = f->node_geom,
    .lightSpeed = c,
    .field_id = f->field_id,
    .elcErrorSpeedFactor = ef,
    .mgnErrorSpeedFactor = mf,
    .rp_type = rp_type,
    .tau = f->info.upwind_tau,
    .excision_bc = excision_flux_bc,
    .lapse = is_gr ? app->vm_geom->lapse_init : 0,
    .shift = is_gr ? app->vm_geom->shift_init : 0,
    .h_ij = is_gr ? app->vm_geom->h_ij_init : 0,
    .h_ij_inv = is_gr ? app->vm_geom->h_ij_inv_init : 0,
    .det_h = is_gr ? app->vm_geom->det_h_init : 0,
    .use_gpu = app->use_gpu,
  };
  bool has_open = false, has_pole = false;
  for (int d = 0; d < app->cdim; ++d) {
    const enum gkyl_field_bc_type *bc = app->field_bc[d];
    bool is_periodic = false;
    for (int i = 0; i < app->num_periodic_dir; ++i) {
      is_periodic = is_periodic || app->periodic_dirs[i] == d;
    }
    for (int e = 0; e < 2; ++e) {
      enum gkyl_dg_maxwell_flux_bc flux_bc = GKYL_DG_MAXWELL_FLUX_BC_NONE;
      if (!is_periodic && bc[e] == GKYL_FIELD_ABSORB) {
        flux_bc = GKYL_DG_MAXWELL_FLUX_BC_ABSORB;
      }
      if (!is_periodic && bc[e] == GKYL_FIELD_OPEN) {
        flux_bc = GKYL_DG_MAXWELL_FLUX_BC_OPEN;
        has_open = true;
      }
      if (!is_periodic && bc[e] == GKYL_FIELD_OPEN_RELAX) {
        if (!(f->info.bc_open_relax_time > 0.0)) {
          gkyl_exit("vm_field: GKYL_FIELD_OPEN_RELAX boundaries need a positive bc_open_relax_time."
          );
        }
        flux_bc = GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX;
        has_open = true;
      }
      // The walls are flux boundary conditions: the flux between the boundary cell and its image
      // in the wall, which on the mapped grid is the reflection in the frame of each node of the
      // face. Their faces do not read the ghost cells.
      if (!is_periodic && bc[e] == GKYL_FIELD_PEC_WALL) {
        flux_bc = GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;
      }
      if (!is_periodic && bc[e] == GKYL_FIELD_SYM_WALL) {
        flux_bc = GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;
      }
      if (!is_periodic && bc[e] == GKYL_FIELD_THETA_POLE && is_gr) {
        // The reflection across the pole flips the theta components, the second ones.
        if (d != 1) {
          gkyl_exit("vm_field: theta-pole boundaries are on the second (theta) coordinate.");
        }
        flux_bc = GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE;
        has_pole = true;
      }
      bool owns_edge = e == 0 ? app->local.lower[d] == app->global.lower[d] :
                                app->local.upper[d] == app->global.upper[d];
      inp_dg_maxwell.bc[d + e * app->cdim] = owns_edge ? flux_bc : GKYL_DG_MAXWELL_FLUX_BC_NONE;
    }
  }
  // With the Serendipity basis at polyOrder = 3 the theta-pole faces are unstable: a time-dependent
  // field grows without bound in the cells at the pole. The tensor basis is stable there.
  if (has_pole && app->basis.b_type == GKYL_BASIS_MODAL_SERENDIPITY && app->poly_order == 3) {
    gkyl_exit("vm_field: theta-pole boundaries of the GR-Maxwell field need the tensor basis at "
              "polyOrder = 3.");
  }
  if (has_open) {
    if (is_gr || !app->pos_map->is_identity) {
      gkyl_exit("vm_field: open boundaries need the Maxwell field (E, B) without a position map.");
    }
    // The held field of the open edges: the initial condition, read in the ghost cells (and
    // relaxed there on the GKYL_FIELD_OPEN_RELAX edges, see vm_field_relax_open_bc).
    f->em_open_held = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
    inp_dg_maxwell.held = f->em_open_held;
  }
  f->conf_flux_surf =
    mkarr(app->use_gpu, gkyl_dg_conf_flux_surf_num_comp(&app->basis, 8), app->local_ext.volume);
  gkyl_array_clear(f->conf_flux_surf, 0.0);
  inp_dg_maxwell.conf_flux_surf = f->conf_flux_surf;
  eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);
  f->eqn_maxwell = gkyl_dg_eqn_acquire(eqn);
  f->calc_flux_surf = gkyl_dg_conf_flux_surf_inew(&(struct gkyl_dg_conf_flux_surf_inp){
    .conf_grid = &app->grid,
    .equation = eqn,
    .mask = app->vm_geom->excision_mask,
    .use_gpu = app->use_gpu,
  });

  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {false};
  for (int d = 0; d < app->cdim; ++d) {
    const enum gkyl_field_bc_type *bc = app->field_bc[d];
    bool is_periodic = false;
    for (int i = 0; i < app->num_periodic_dir; ++i) {
      is_periodic = is_periodic || app->periodic_dirs[i] == d;
    }
    bool has_flux_bc = !is_periodic && (bc[0] == GKYL_FIELD_ABSORB || bc[1] == GKYL_FIELD_ABSORB ||
                                        vm_field_bc_is_open(bc[0]) || vm_field_bc_is_open(bc[1]));
    if (has_flux_bc && f->field_id != GKYL_FIELD_E_B) {
      gkyl_exit("vm_field: absorbing and open boundaries are only supported with the standard "
                "Maxwell field (E_B).");
    }
  }

  // Maxwell solver
  f->slvr = gkyl_hyper_dg_new(
    &app->grid, &app->basis, eqn, app->cdim, up_dirs, zero_flux_flags, 1, app->use_gpu
  );
  if (app->vm_geom->excision_mask) {
    gkyl_hyper_dg_set_mask(f->slvr, app->vm_geom->excision_mask);
  }

  // Check if limiter_fac is specified for adjusting how much diffusion is applied through slope limiter
  // If not specified, set to 0.0 and updater sets default behavior (1/sqrt(3); see gkyl_dg_calc_em_vars.h)
  double limiter_fac = f->info.limiter_fac == 0 ? 0.0 : f->info.limiter_fac;
  if (f->limit_em && f->has_bvar) {
    // The slope limiter does not keep the discrete divergence of B that the Maxwell solver
    // preserves, and b = B/|B| of a PKPM species follows the limited field.
    gkyl_exit(
      "vm_field: the limiter of the electromagnetic fields (limit_em) is not supported with PKPM "
      "species."
    );
  }
  if (f->limit_em && app->poly_order != 1) {
    gkyl_exit("vm_field: the limiter of the electromagnetic fields (limit_em) needs polyOrder = 1."
    );
  }

  // Volume element of the evolved field at the nodes, divided out by the limiter: |sqrt(det(h_ij))|
  // of a GR field, times the position-map Jacobian.
  struct gkyl_array *vol_nodal = 0;
  if (f->limit_em && (is_gr || !app->pos_map->is_identity)) {
    int num_nodes = 1 << app->cdim;
    struct gkyl_array *vol_nodal_ho = gkyl_array_new(GKYL_DOUBLE, num_nodes, app->local_ext.volume);
    gkyl_array_clear(vol_nodal_ho, 1.0);
    if (is_gr) {
      const struct gkyl_array *det_h = app->vm_geom->det_h_init->nodal_arr_vol_host;
      assert(det_h->ncomp == num_nodes && det_h->size == vol_nodal_ho->size);
      const double *det_h_d = det_h->data;
      double *vol_d = vol_nodal_ho->data;
      for (long i = 0; i < num_nodes * (long)vol_nodal_ho->size; ++i) {
        vol_d[i] = fabs(det_h_d[i]);
      }
    }
    if (!app->pos_map->is_identity) {
      gkyl_vlasov_position_map_rescale_jacobpos_conf(
        app->pos_map, &app->local_ext, vol_nodal_ho, vol_nodal_ho
      );
    }
    if (app->use_gpu) {
      vol_nodal = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_nodes, app->local_ext.volume);
      gkyl_array_copy(vol_nodal, vol_nodal_ho);
    } else {
      vol_nodal = gkyl_array_acquire(vol_nodal_ho);
    }
    gkyl_array_release(vol_nodal_ho);
  }
  f->calc_em_vars = 0;
  if (f->limit_em) {
    f->calc_em_vars = gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &app->basis,
      .mem_range = &app->local_ext,
      .c = c,
      .node_geom = f->node_geom,
      .vol_nodal = vol_nodal,
      .limiter_fac = limiter_fac,
      .use_gpu = app->use_gpu,
    });
  }
  if (vol_nodal) {
    gkyl_array_release(vol_nodal);
  }

  // determine which directions are not periodic
  int num_periodic_dir = app->num_periodic_dir, is_np[3] = {1, 1, 1};
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  for (int dir = 0; dir < app->cdim; ++dir) {
    f->lower_bc[dir] = f->upper_bc[dir] = GKYL_FIELD_COPY;
    if (is_np[dir]) {
      const enum gkyl_field_bc_type *bc = app->field_bc[dir];

      f->lower_bc[dir] = bc[0];
      f->upper_bc[dir] = bc[1];
    }
  }
  if (is_gr) {
    vm_field_check_gr_walls(app, f);
  }

  f->use_ghost_current = false;
  if (f->info.use_ghost_current) {
    if (app->cdim != 1 || app->num_periodic_dir != 1) {
      gkyl_exit("vm_field: ghost currents need one periodic configuration-space dimension.");
    }
    f->use_ghost_current = true;
    f->ghost_current = mkarr(app->use_gpu, 1, app->local_ext.volume);
    if (app->use_gpu) {
      f->red_ghost_current = gkyl_cu_malloc(sizeof(double[1]));
    }
  }

  // The magnetic unit vector b = B/|B| (p=1) by nodal normalization, its weak gradient with the
  // geometry of the PKPM species at the nodes of b, and the physical time derivative of the fields
  // of the stage with d_t B/|B| (zero for a static field).
  if (f->has_bvar) {
    int num_basis = app->basis.num_basis;
    long num_cells = app->local_ext.volume;
    f->tot_em = mkarr(app->use_gpu, 8 * num_basis, num_cells);
    f->bvar = mkarr(app->use_gpu, 3 * num_basis, num_cells);
    f->grad_b = mkarr(app->use_gpu, app->cdim * 3 * num_basis, num_cells);
    gkyl_array_clear(f->grad_b, 0.0);
    f->dt_em_no_J = mkarr(app->use_gpu, 8 * num_basis, num_cells);
    gkyl_array_clear(f->dt_em_no_J, 0.0);
    f->dtB_over_magB = mkarr(app->use_gpu, 3 * num_basis, num_cells);
    gkyl_array_clear(f->dtB_over_magB, 0.0);
    struct gkyl_dg_node_geom *bvar_node_geom = vm_pkpm_species_node_geom_acquire(app, 0);
    struct gkyl_dg_calc_pkpm_bvar_inp bvar_inp = {
      .conf_grid = &app->grid,
      .conf_basis = &app->basis,
      .node_geom = bvar_node_geom,
      .use_gpu = app->use_gpu,
    };
    for (int d = 0; d < app->cdim; ++d) {
      bvar_inp.edge[d] = vm_field_bvar_edge(app, d, 0);
      bvar_inp.edge[d + app->cdim] = vm_field_bvar_edge(app, d, 1);
    }
    f->calc_bvar = gkyl_dg_calc_pkpm_bvar_inew(&bvar_inp);
    gkyl_dg_node_geom_release(bvar_node_geom);
    f->bvar_edge = mkarr(app->use_gpu, 3 * (num_basis / 2), num_cells);
    gkyl_array_clear(f->bvar_edge, 0.0);
  }

  f->use_geom_sources = false;
  f->geom_source = 0;
  f->calc_geom_source = 0;

  // Geometric sources are only active for GR_D_B fields. For that model,
  // use the input flag, which defaults to true in Lua.
  bool use_geom_sources = f->field_id == GKYL_FIELD_GR_D_B && f->info.use_geom_sources;
  if (use_geom_sources) {
    f->use_geom_sources = true;
    f->geom_source = mkarr(app->use_gpu, 8 * app->basis.num_basis, app->local_ext.volume);
    struct gkyl_dg_gr_maxwell_geom_source_inp inp_geom_source = {
      .conf_basis = &app->basis,
      .conf_grid = &app->grid,
      .field_id = f->field_id,
      .chi = ef,
      .gamma = mf,
      .K_phi = K_phi,
      .K_psi = K_psi,
      .use_gpu = app->use_gpu,
    };
    f->calc_geom_source = gkyl_dg_gr_maxwell_geom_source_inew(&inp_geom_source);
  }

  // allocate buffer for applying BCs
  long buff_sz = 0;
  // compute buffer size needed
  for (int dir = 0; dir < app->cdim; ++dir) {
    long vol = GKYL_MAX2(app->lower_skin[dir].volume, app->upper_skin[dir].volume);
    buff_sz = buff_sz > vol ? buff_sz : vol;
  }
  f->bc_buffer = mkarr(app->use_gpu, 8 * app->basis.num_basis, buff_sz);

  for (int d = 0; d < app->cdim; ++d) {
    // Lower BC updater. Copy BCs by default.
    enum gkyl_bc_basic_type bctype = GKYL_BC_COPY;
    if (f->lower_bc[d] == GKYL_FIELD_COPY) {
      bctype = GKYL_BC_COPY;
    } else if (f->lower_bc[d] == GKYL_FIELD_PEC_WALL) {
      bctype = GKYL_BC_MAXWELL_PEC;
    } else if (f->lower_bc[d] == GKYL_FIELD_SYM_WALL) {
      bctype = GKYL_BC_MAXWELL_SYM;
    } else if (f->lower_bc[d] == GKYL_FIELD_RESERVOIR) {
      bctype = GKYL_BC_MAXWELL_RESERVOIR;
    } else if (f->lower_bc[d] == GKYL_FIELD_FIXED_FUNC) {
      bctype = GKYL_BC_FIXED_FUNC;
    } else if (f->lower_bc[d] == GKYL_FIELD_THETA_POLE) {
      bctype = GKYL_BC_MAXWELL_THETA_POLE;
    }

    f->bc_lo[d] = gkyl_bc_basic_new(
      d, GKYL_LOWER_EDGE, bctype, app->basis_on_dev, &app->lower_skin[d], &app->lower_ghost[d],
      f->em->ncomp, app->cdim, app->use_gpu
    );

    // Upper BC updater. Copy BCs by default.
    bctype = GKYL_BC_COPY;
    if (f->upper_bc[d] == GKYL_FIELD_COPY) {
      bctype = GKYL_BC_COPY;
    } else if (f->upper_bc[d] == GKYL_FIELD_PEC_WALL) {
      bctype = GKYL_BC_MAXWELL_PEC;
    } else if (f->upper_bc[d] == GKYL_FIELD_SYM_WALL) {
      bctype = GKYL_BC_MAXWELL_SYM;
    } else if (f->upper_bc[d] == GKYL_FIELD_RESERVOIR) {
      bctype = GKYL_BC_MAXWELL_RESERVOIR;
    } else if (f->upper_bc[d] == GKYL_FIELD_FIXED_FUNC) {
      bctype = GKYL_BC_FIXED_FUNC;
    } else if (f->upper_bc[d] == GKYL_FIELD_THETA_POLE) {
      bctype = GKYL_BC_MAXWELL_THETA_POLE;
    }
    f->bc_up[d] = gkyl_bc_basic_new(
      d, GKYL_UPPER_EDGE, bctype, app->basis_on_dev, &app->upper_skin[d], &app->upper_ghost[d],
      f->em->ncomp, app->cdim, app->use_gpu
    );

    if (f->lower_bc[d] == GKYL_FIELD_FIXED_FUNC) {
      f->bc_buffer_lo_fixed[d] = mkarr(app->use_gpu, f->em->ncomp, app->lower_ghost[d].volume);
    }
    if (f->upper_bc[d] == GKYL_FIELD_FIXED_FUNC) {
      f->bc_buffer_up_fixed[d] = mkarr(app->use_gpu, f->em->ncomp, app->upper_ghost[d].volume);
    }
  }

  gkyl_dg_eqn_release(eqn);

  // Set the type-specific dispatch methods (Vlasov-Maxwell).
  f->update_func = f->has_bvar ? vm_field_update_bvar : vm_field_update;
  f->combine_func = vm_field_combine;
  f->copy_range_func = vm_field_copy_range;
  f->apply_ic_func = vm_field_apply_ic;
  f->apply_bc_func = vm_field_apply_bc;
  f->limiter_func = vm_field_limiter;
  f->complete_update_func = vm_field_complete_update;
  f->calc_ext_em_func = vm_field_calc_ext_em;
  f->calc_app_current_func = vm_field_calc_app_current;
  f->calc_ext_pot_func = vm_field_calc_ext_pot;
  f->calc_energy_func = vm_field_calc_energy;
  f->write_func = vm_field_write;
  f->write_energy_func = vm_field_write_energy;
  f->calc_diag_vars_func = vm_field_calc_diag_vars;
  f->from_file_func = vm_field_from_file;
  f->release_func = vm_field_release;

  return f;
}

void
vm_field_apply_ic(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *fin[], double t0
)
{
  (void)fin; // unused: the Vlasov-Maxwell IC comes from the field init function.
  if (!app->has_field) {
    return;
  }

  int poly_order = app->poly_order;
  if (field->is_mapped) {
    // On the grid mapped by mapc2p: the fields of the init function at the positions of the
    // nodes, in the Cartesian components of the physical space, projected with the Jacobian of
    // the map (extended range, as below).
    gkyl_dg_geom_proj_jac(
      field->dg_geom, &app->basis, &app->local_ext, t0, field->info.init, field->info.ctx, 8,
      field->em_host
    );
  } else {
    // Project the (physical-space) EM field IC on the physical coordinates of the
    // (possibly mapped) conf mesh via the position-map c2p (identity => no effect).
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = poly_order + 1,
      .num_ret_vals = 8,
      .eval = field->info.init,
      .ctx = field->info.ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });

    // run updater; need to project onto extended range for ease of handling
    // subsequent operations over extended range such as magnetic field unit vector computation
    // This is needed to fill the corner cells as the corner cells may not be filled by
    // boundary conditions and we cannot divide by 0 anywhere or the weak divisions will fail
    gkyl_proj_on_basis_advance(proj, t0, &app->local_ext, field->em_host);
    gkyl_proj_on_basis_release(proj);
  }

  if (field->field_id == GKYL_FIELD_GR_D_B) {
    // The input function is specified in primitive variables. Preserve that in em_no_J
    // and rescale to the conservative J-weighted fields used for evolution.
    gkyl_array_copy(field->em_no_J, field->em_host);
    gkyl_dg_gr_maxwell_rescale_Jc(
      &app->basis, &app->local_ext, app->vm_geom->det_h, field->em_no_J, field->em, app->use_gpu
    );
    // On a mapped conf mesh the evolved field also carries the (cell-constant)
    // position-map Jacobian: J_pos*J_c*(D,B).
    if (!app->pos_map->is_identity) {
      gkyl_vlasov_position_map_rescale_jacobpos_conf(
        app->pos_map, &app->local_ext, field->em, field->em
      );
    }
  } else if (field->weight_by_pos_jacob) {
    // Physical E, B were projected into em_host/em_no_J; store the J-weighted
    // fields evolved by the mapped Maxwell solver (em = J*E, J*B).
    gkyl_array_copy(field->em_no_J, field->em_host);
    gkyl_vlasov_position_map_rescale_jacobpos_conf(
      app->pos_map, &app->local_ext, field->em_no_J, field->em
    );
  } else if (app->use_gpu) {
    gkyl_array_copy(field->em, field->em_host);
  }
  // Excised cells start empty, but for those of the rim with a fixed-function boundary condition
  // on the surface of the excised cells, which hold the initial condition as the ghost cells of
  // such an edge do; no updater changes them.
  if (app->vm_geom->excision_live) {
    vm_excision_empty(app, app->vm_geom, field->excision_bc == GKYL_FIELD_FIXED_FUNC, field->em);
  }
  vm_field_buffer_fixed_func_bc(app, field);
  // The held field of the open BCs is the initial condition (ghost cells included).
  if (field->em_open_held) {
    gkyl_array_copy(field->em_open_held, field->em);
  }
  // Apply limiter at t=0 to insure slopes are well-behaved at beginning of simulation
  vm_field_limiter(app, field, field->em);

  // pre-compute external EM field and applied current if present
  // pre-computation necessary in case external EM field or applied current
  // are time-independent and not computed in the time-stepping loop
  vm_field_calc_ext_em(app, field, t0);
  vm_field_calc_app_current(app, field, t0);

  if (field->has_bvar) {
    // b of the initial field (which includes the external field, so after it), over the extended
    // range: the boundary conditions of the species read it in the ghost cells. The boundary
    // conditions may not fill the corner cells, which hold the projection of the initial field.
    vm_field_apply_bc(app, field, field->em);
    vm_field_calc_bvar(app, field, field->em);
  }
}

void
vm_field_calc_ext_pot(gkyl_vlasov_app *app, struct vm_field *field, double tm)
{
  // No external potentials in Vlasov-Maxwell.
}

void
vm_field_calc_ext_em(gkyl_vlasov_app *app, struct vm_field *field, double tm)
{
  if (field->has_ext_em) {
    gkyl_proj_on_basis_advance(field->ext_em_proj, tm, &app->local_ext, field->ext_em_host);
    if (app->use_gpu) {
      // Note: ext_em_host is same as ext_em when not on GPUs.
      gkyl_array_copy(field->ext_em, field->ext_em_host);
    }
  }
}

void
vm_field_calc_app_current(gkyl_vlasov_app *app, struct vm_field *field, double tm)
{
  if (field->has_app_current) {
    gkyl_proj_on_basis_advance(
      field->app_current_proj, tm, &app->local_ext, field->app_current_host
    );
    gkyl_array_copy(field->app_current, field->app_current_host);
    // On a mapped mesh the field evolves J*E, so the current it is driven by is J*J_app (like the
    // species current, a moment of J_x*J_v*f); app_current_host keeps the physical current.
    if (field->weight_by_pos_jacob) {
      gkyl_vlasov_position_map_rescale_jacobpos_conf(
        app->pos_map, &app->local_ext, field->app_current, field->app_current
      );
    }
  }
}

void
vm_field_accumulate_current(
  gkyl_vlasov_app *app, const struct gkyl_array *fin[], const struct gkyl_array *fluidin[],
  struct gkyl_array *emout
)
{
  // Accumulate the current of each species onto the E rows (kinetic: -q/eps0 M1; Euler fluids
  // coupled explicitly: -q/(m eps0) rho u).
  int num_species = app->num_species;
  for (int i = 0; i < num_species; ++i) {
    vlasov_species_accumulate_field_coupling(app, &app->species[i], fin[i], fluidin[i], emout);
  }

  // Accumulate the applied current onto the E rows, unless the fluid-EM coupling is implicit: its
  // source step applies it (vm_fluid_em_coupling.c).
  if (app->field->has_app_current && !app->has_fluid_em_coupling) {
    gkyl_array_accumulate_range(
      emout, -1.0 / app->field->info.epsilon0, app->field->app_current, &app->local
    );
  }
}

void
vm_field_accumulate_geom_sources(
  gkyl_vlasov_app *app, const struct gkyl_array *emin, const struct vm_geom *vm_geom,
  struct gkyl_array *emout
)
{
  // Accumulate the geometric source terms onto the fields .
  // Accumulate *only* if there is geometry sources to accumulate.
  if (app->field->use_geom_sources) {
    gkyl_array_clear(app->field->geom_source, 0.0);
    gkyl_dg_gr_maxwell_geom_source_advance(
      app->field->calc_geom_source, &app->local, vm_geom->geom_factor_con, emin,
      app->field->geom_source
    );
    gkyl_array_accumulate_range(emout, 1.0, app->field->geom_source, &app->local);
  }
}

void
vm_field_limiter(gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *em)
{
  if (field->limit_em) {
    // Limit the slopes of the solution
    gkyl_dg_calc_em_vars_limiter(field->calc_em_vars, &app->local, em);

    // Apply boundary conditions after limiting solution
    vm_field_apply_bc(app, field, em);
  }
}

// Combine the RK stages of the field state (out = c1*arr1 + c2*arr2) over the extended range.
void
vm_field_combine(
  gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, double c1,
  const struct gkyl_array *arr1, double c2, const struct gkyl_array *arr2
)
{
  array_combine(out, c1, arr1, c2, arr2, &app->local_ext);
}

// Copy the field state (out = inp) over the extended range.
void
vm_field_copy_range(
  gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, const struct gkyl_array *inp
)
{
  gkyl_array_copy_range(out, inp, &app->local_ext);
}

// Vlasov-Maxwell field update: compute the RHS of Maxwell's equations.
double
vm_field_update(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
)
{
  return vm_field_rhs(app, app->field, emin, emout);
}

// Transport step of the staggered operator split: the right-hand side of the stage with zero E
// rows. The transport step does not advance E (the source step does), so B drifts with the E of
// the source step; the terms of the B rows that depend on B (divergence cleaning of the magnetic
// field, the flux of an absorbing edge) follow the stages.
static double
vm_field_update_split(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
)
{
  double dt_out = vm_field_rhs(app, app->field, emin, emout);
  gkyl_array_set_offset(emout, 0.0, app->field->app_current, 0);
  return dt_out;
}

void
vm_field_physical(
  gkyl_vlasov_app *app, const struct vm_field *field, const struct gkyl_range *range,
  const struct gkyl_array *em, struct gkyl_array *em_no_J
)
{
  if (field->is_mapped) {
    gkyl_dg_maxwell_divide_map_jac(&app->basis, range, field->node_geom, em, em_no_J);
  } else {
    gkyl_vlasov_position_map_divide_jacobpos_conf(app->pos_map, range, em->ncomp, em, em_no_J);
  }
}

void
vm_field_weight_by_jacob(
  gkyl_vlasov_app *app, const struct vm_field *field, const struct gkyl_range *range, int num_comp,
  const struct gkyl_array *in, int comp_in, struct gkyl_array *out
)
{
  for (int c = 0; c < num_comp; ++c) {
    gkyl_dg_mul_op_range(&app->basis, c, out, 0, field->jacob, comp_in + c, in, range);
  }
}

void
vm_field_calc_bvar(gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em)
{
  struct timespec tm = gkyl_wall_clock();

  // Physical fields of the stage (the evolved em carries the position-map Jacobian).
  gkyl_vlasov_position_map_divide_jacobpos_conf(
    app->pos_map, &app->local_ext, em->ncomp, em, field->em_no_J
  );
  gkyl_array_clear(field->tot_em, 0.0);
  gkyl_array_set(field->tot_em, 1.0, field->em_no_J);
  if (field->has_ext_em) {
    gkyl_array_accumulate_range(field->tot_em, 1.0, field->ext_em, &app->local_ext);
  }
  // Assumes magnetic field boundary conditions applied so the unit vector is
  // defined everywhere in the extended domain.
  gkyl_dg_calc_pkpm_bvar_advance(field->calc_bvar, &app->local_ext, field->tot_em, field->bvar);
  // The field direction on the exterior side of the edges of the domain, by the boundary condition
  // of the field on each: what the face fluxes of the PKPM species read beyond an edge.
  gkyl_dg_calc_pkpm_bvar_edge(
    field->calc_bvar, &app->local, field->em_no_J, field->tot_em, field->bvar, field->bvar_edge
  );
  // Weak gradient of b for the mirror terms (div b); beyond an edge b is the exterior direction.
  gkyl_dg_calc_pkpm_bvar_grad(
    field->calc_bvar, &app->local, field->bvar, field->bvar_edge, field->grad_b
  );

  app->stat.field_em_vars_tm += gkyl_time_diff_now_sec(tm);
}

// Physical time derivative of the fields from a right-hand side of the evolved ones (which carry
// the position-map Jacobian), and d_t B/|B| at the nodes of b (tot_em holds the physical fields
// the right-hand side was computed from). A static field keeps both zero.
static void
vm_field_calc_dtB(gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *rhs)
{
  if (field->info.is_static) {
    return;
  }
  gkyl_vlasov_position_map_divide_jacobpos_conf(
    app->pos_map, &app->local, rhs->ncomp, rhs, field->dt_em_no_J
  );
  gkyl_dg_calc_pkpm_bvar_dtB_over_magB(
    field->calc_bvar, &app->local, field->tot_em, field->dt_em_no_J, field->dtB_over_magB
  );
}

void
vm_field_calc_diag_vars(gkyl_vlasov_app *app, struct vm_field *field)
{
  vm_field_calc_bvar(app, field, field->em);
  if (!field->info.is_static) {
    // emnew is free scratch between time steps.
    gkyl_array_clear(field->cflrate, 0.0);
    gkyl_array_clear(field->emnew, 0.0);
    vm_field_maxwell_rhs(app, field, field->em, field->emnew);
    vm_field_calc_dtB(app, field, field->emnew);
  }
}

// Field update of a stage with PKPM species: b of the stage fields first (the species read it),
// then the right-hand side of Maxwell's equations, which does not depend on the species and whose
// magnetic part is the d_t B of the first-harmonic force terms.
double
vm_field_update_bvar(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
)
{
  vm_field_calc_bvar(app, app->field, emin);
  double dt_out = vm_field_rhs(app, app->field, emin, emout);
  vm_field_calc_dtB(app, app->field, emout);
  return dt_out;
}

// The same in the transport step of the staggered operator split (zero E rows).
static double
vm_field_update_split_bvar(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
)
{
  vm_field_calc_bvar(app, app->field, emin);
  double dt_out = vm_field_update_split(app, stage, tcurr, fin, fluidin, emin, emout);
  vm_field_calc_dtB(app, app->field, emout);
  return dt_out;
}

// Completion of a stage of the transport step of the staggered operator split: the currents of
// all species (and the applied current) enter the source step, so the stage only finalizes
// emout = emin + dt*RHS.
static void
vm_field_complete_update_split(
  gkyl_vlasov_app *app, double dt, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
)
{
  gkyl_array_accumulate(gkyl_array_scale(emout, dt), 1.0, emin);
}

double
vm_field_ghost_current_mean(
  gkyl_vlasov_app *app, struct vm_field *field, double fac, const struct gkyl_array *arr
)
{
  double avals_ghost_current[1], avals_ghost_current_global[1];
  // First set the scalar ghost current array to fac / nx times the leading coefficient, where nx
  // is the number of x cells.
  gkyl_array_set_range(field->ghost_current, fac / app->grid.cells[0], arr, &app->local);
  // Sum over the whole domain for the global average.
  if (app->use_gpu) {
    gkyl_array_reduce_range(field->red_ghost_current, field->ghost_current, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(
      avals_ghost_current, field->red_ghost_current, sizeof(double[1]), GKYL_CU_MEMCPY_D2H
    );
  } else {
    gkyl_array_reduce_range(avals_ghost_current, field->ghost_current, GKYL_SUM, &app->local);
  }
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_SUM, 1, avals_ghost_current, avals_ghost_current_global
  );
  return avals_ghost_current_global[0];
}

void
vm_field_accumulate_ghost_current(
  gkyl_vlasov_app *app, struct vm_field *field, double fac, const struct gkyl_array *current,
  struct gkyl_array *target
)
{
  if (field->use_ghost_current) {
    double mean = vm_field_ghost_current_mean(app, field, fac, current);
    // Set the scalar ghost current array to the global average current and accumulate to the
    // electric field, weighted by the position-map Jacobian like the field it drives (a uniform
    // current is then no source of E on a position map).
    gkyl_array_clear(field->ghost_current, mean);
    if (field->weight_by_pos_jacob) {
      gkyl_vlasov_position_map_rescale_jacobpos_conf(
        app->pos_map, &app->local, field->ghost_current, field->ghost_current
      );
    }
    gkyl_array_accumulate_range(target, 1.0, field->ghost_current, &app->local);
  }
}

void
vm_field_set_source_split(gkyl_vlasov_app *app, struct vm_field *field)
{
  // The split advances E in the source step only (with the resistive layer): the correction
  // potential of div(E) would be driven by an E the transport step does not advance.
  if (field->info.elcErrorSpeedFactor != 0.0) {
    gkyl_exit(
      "vm_field: divergence cleaning of the electric field is not supported with the implicit "
      "fluid-EM coupling."
    );
  }
  field->update_func = field->has_bvar ? vm_field_update_split_bvar : vm_field_update_split;
  field->complete_update_func = vm_field_complete_update_split;
}

// Vlasov-Maxwell completion of the field update: accumulate the species current
// onto the field RHS (unless the field is static), then finalize the explicit
// step emout = emin + dt*RHS.
void
vm_field_complete_update(
  gkyl_vlasov_app *app, double dt, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
)
{
  struct timespec wst = gkyl_wall_clock();

  // (can't accumulate current when field is static)
  if (!app->field->info.is_static) {
    // Accumulate the species and applied currents onto the E rows, and the damping of E by the
    // resistive layer.
    vm_field_accumulate_current(app, fin, fluidin, emout);
    if (app->field->has_sigma && app->field->field_id != GKYL_FIELD_GR_D_B) {
      gkyl_dg_calc_resistive_layer_advance(app->field->sigma_slvr, &app->local, emin, emout);
    }
    app->stat.current_tm += gkyl_time_diff_now_sec(wst);
  }

  // Accumulate geometric source terms onto the field RHS (a static field does not change).
  if (app->field->use_geom_sources && !app->field->info.is_static) {
    vm_field_accumulate_geom_sources(app, emin, app->vm_geom, emout);
  }

  // complete update of field (even when field is static, it is
  // safest to do this accumulate as it ensure emout = emin)
  gkyl_array_accumulate(gkyl_array_scale(emout, dt), 1.0, emin);
}

// Compute the RHS for field update, returning maximum stable time-step.
double
vm_field_rhs(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  double dt_out = DBL_MAX;

  gkyl_array_clear(field->cflrate, 0.0);
  gkyl_array_clear(rhs, 0.0);

  if (!field->info.is_static) {
    vm_field_maxwell_rhs(app, field, em, rhs);

    gkyl_array_reduce_range(field->omega_cfl, field->cflrate, GKYL_MAX, &app->local);

    app->stat.n_field_omega_cfl += 1;
    struct timespec tm = gkyl_wall_clock();

    double omega_cfl_ho[1];
    if (app->use_gpu) {
      gkyl_cu_memcpy(omega_cfl_ho, field->omega_cfl, sizeof(double), GKYL_CU_MEMCPY_D2H);
    } else {
      omega_cfl_ho[0] = field->omega_cfl[0];
    }
    dt_out = app->cfl / omega_cfl_ho[0];

    if (field->psi_damp_rate > 0.0) {
      // Damping of the correction potential psi of div(B): d(psi)/dt = -psi_damp_rate psi, an
      // explicit source that the step resolves like the transport.
      int nb = app->basis.num_basis;
      gkyl_array_set_offset(field->psi_damp, 1.0, em, 7 * nb);
      gkyl_array_accumulate_offset(rhs, -field->psi_damp_rate, field->psi_damp, 7 * nb);
      dt_out = app->cfl / (omega_cfl_ho[0] + field->psi_damp_rate);
    }

    app->stat.field_omega_cfl_tm += gkyl_time_diff_now_sec(tm);
  }

  app->stat.field_rhs_tm += gkyl_time_diff_now_sec(wst);

  return dt_out;
}

void
vm_field_relax_open_bc(gkyl_vlasov_app *app, struct vm_field *field, double dt)
{
  // Only the Maxwell field (E, B) has open boundaries (field_id and info are read before the
  // members of the Maxwell field); the equation object relaxes the held field of its
  // GKYL_FIELD_OPEN_RELAX edges, if any.
  if (field->field_id == GKYL_FIELD_E_B && field->info.bc_open_relax_time > 0.0) {
    // The exact relaxation over the step of d(held)/dt = (mirror image - held)/t_relax.
    double frac = -expm1(-dt / field->info.bc_open_relax_time);
    gkyl_dg_maxwell_relax_held(field->eqn_maxwell, frac, field->em);
  }
}

// Determine which directions are periodic and which directions are not periodic,
// and then apply boundary conditions for EM fields
void
vm_field_apply_bc(gkyl_vlasov_app *app, const struct vm_field *field, struct gkyl_array *f)
{
  struct timespec wst = gkyl_wall_clock();

  int num_periodic_dir = app->num_periodic_dir, cdim = app->cdim;
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, num_periodic_dir, app->periodic_dirs, f
  );
  // The ghost cells of the wedge directions take the periodic image too, whose E and B are
  // rotated below.
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, field->num_wedge_dirs, field->wedge_dirs, f
  );

  int is_np_bc[3] = {1, 1, 1}; // flags to indicate if direction is not periodic
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np_bc[app->periodic_dirs[d]] = 0;
  }

  for (int d = 0; d < cdim; ++d) {
    if (is_np_bc[d]) {
      switch (field->lower_bc[d]) {
        case GKYL_FIELD_COPY:
        case GKYL_FIELD_ABSORB:
        case GKYL_FIELD_PEC_WALL:
        case GKYL_FIELD_SYM_WALL:
        case GKYL_FIELD_THETA_POLE:
        case GKYL_FIELD_RESERVOIR:
        case GKYL_FIELD_OPEN:
        case GKYL_FIELD_OPEN_RELAX:
          gkyl_bc_basic_advance(field->bc_lo[d], field->bc_buffer, f);
          break;

        case GKYL_FIELD_FIXED_FUNC:
          gkyl_bc_basic_advance(
            field->bc_lo[d], vm_field_get_fixed_func_bc_buffer(field, d, GKYL_LOWER_EDGE), f
          );
          break;

        case GKYL_FIELD_WEDGE:
          if (field->wedge_lo[d]) {
            gkyl_dg_bc_wedge_advance(field->wedge_lo[d], f);
          }
          break;

        default:
          break;
      }

      switch (field->upper_bc[d]) {
        case GKYL_FIELD_COPY:
        case GKYL_FIELD_ABSORB:
        case GKYL_FIELD_PEC_WALL:
        case GKYL_FIELD_SYM_WALL:
        case GKYL_FIELD_THETA_POLE:
        case GKYL_FIELD_RESERVOIR:
        case GKYL_FIELD_OPEN:
        case GKYL_FIELD_OPEN_RELAX:
          gkyl_bc_basic_advance(field->bc_up[d], field->bc_buffer, f);
          break;

        case GKYL_FIELD_FIXED_FUNC:
          gkyl_bc_basic_advance(
            field->bc_up[d], vm_field_get_fixed_func_bc_buffer(field, d, GKYL_UPPER_EDGE), f
          );
          break;

        case GKYL_FIELD_WEDGE:
          if (field->wedge_up[d]) {
            gkyl_dg_bc_wedge_advance(field->wedge_up[d], f);
          }
          break;

        default:
          break;
      }
    }
  }

  gkyl_comm_array_sync(app->comm, &app->local, &app->local_ext, f);

  app->stat.field_bc_tm += gkyl_time_diff_now_sec(wst);
}

void
vm_field_write(gkyl_vlasov_app *app, double tm, int frame, const struct gkyl_array *fin[])
{
  struct timespec wst = gkyl_wall_clock();

  // The field frame also stores the last step of the staggered operator split (zero without it)
  // and the suggested step.
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
    .dt_prev = app->op_split_dt_prev,
    .dt_suggested = app->dt_suggested,
    .is_staggered = app->op_split_sync_failed,
  });

  const char *fmt = "%s-field_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, frame);
  char fileNm[sz + 1]; // Ensures no buffer overflow.
  snprintf(fileNm, sizeof fileNm, fmt, app->name, frame);

  const struct gkyl_array *field_to_write = app->field->em_host;
  if (app->field->field_id == GKYL_FIELD_GR_D_B) {
    // For GR Maxwell, write primitive D/B fields by default.
    gkyl_dg_gr_maxwell_divide_Jc(
      &app->basis, &app->local, app->vm_geom->det_h, app->field->em, app->field->em_no_J,
      app->use_gpu
    );

    if (app->use_gpu) {
      gkyl_array_copy(app->field->em_no_J_host, app->field->em_no_J);
    }
    // On a mapped mesh em_no_J still carries the position-map Jacobian.
    if (!app->pos_map->is_identity) {
      gkyl_vlasov_position_map_divide_jacobpos_conf(
        app->pos_map, &app->local, app->field->em_no_J_host->ncomp, app->field->em_no_J_host,
        app->field->em_no_J_host
      );
    }
    field_to_write = app->field->em_no_J_host;
  } else if (app->field->weight_by_pos_jacob) {
    // Write the physical E, B (divide the stored J*E, J*B by the conf Jacobian).
    if (app->use_gpu) {
      gkyl_array_copy(app->field->em_host, app->field->em);
    }
    gkyl_vlasov_position_map_divide_jacobpos_conf(
      app->pos_map, &app->local, app->field->em_host->ncomp, app->field->em_host,
      app->field->em_no_J_host
    );
    field_to_write = app->field->em_no_J_host;
  } else if (app->field->is_mapped) {
    // Write the fields in the Cartesian components of the physical space: the evolved fields
    // without the Jacobian of the map.
    gkyl_dg_maxwell_divide_map_jac(
      &app->basis, &app->local, app->field->node_geom, app->field->em, app->field->em_no_J
    );
    if (app->use_gpu) {
      gkyl_array_copy(app->field->em_host, app->field->em);
      gkyl_array_copy(app->field->em_no_J_host, app->field->em_no_J);
    }
    field_to_write = app->field->em_no_J_host;
  } else if (app->use_gpu) {
    // Copy data from device to host before writing it out.
    gkyl_array_copy(app->field->em_host, app->field->em);
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, field_to_write, fileNm);

  if (app->field->is_mapped) {
    // The evolved fields of the frame, read by a restart (the fields of the frame are their
    // quotient by the Jacobian of the map, gkyl_dg_maxwell_divide_map_jac).
    cstr fileNm_restart = cstr_from_fmt("%s-field_restart_%d.gkyl", app->name, frame);
    gkyl_comm_array_write(
      app->comm, &app->grid, &app->local, mt, app->field->em_host, fileNm_restart.str
    );
    cstr_drop(&fileNm_restart);
  }

  if (app->field->has_ext_em) {
    // Only write out external fields at t=0 or if they are time-dependent.
    if (frame == 0 || app->field->ext_em_evolve) {
      const char *fmt_ext_em = "%s-field_ext_em_%d.gkyl";
      int sz_ext_em = gkyl_calc_strlen(fmt_ext_em, app->name, frame);
      char fileNm_ext_em[sz_ext_em + 1]; // Ensures no buffer overflow.
      snprintf(fileNm_ext_em, sizeof fileNm_ext_em, fmt_ext_em, app->name, frame);

      // External EM field computed with project on basis, so just use host copy.
      vm_field_calc_ext_em(app, app->field, tm);

      gkyl_comm_array_write(
        app->comm, &app->grid, &app->local, mt, app->field->ext_em_host, fileNm_ext_em
      );
    }
  }
  if (app->field->has_app_current) {
    // Only write the applied current at t=0 or if it is time-dependent.
    if (frame == 0 || app->field->app_current_evolve) {
      const char *fmt_app_current = "%s-field_app_current_%d.gkyl";
      int sz_app_current = gkyl_calc_strlen(fmt_app_current, app->name, frame);
      char fileNm_app_current[sz_app_current + 1]; // Ensures no buffer overflow.
      snprintf(fileNm_app_current, sizeof fileNm_app_current, fmt_app_current, app->name, frame);

      // Applied current computed with project on basis, so just use host copy.
      vm_field_calc_app_current(app, app->field, tm);

      gkyl_comm_array_write(
        app->comm, &app->grid, &app->local, mt, app->field->app_current_host, fileNm_app_current
      );
    }
  }

  vlasov_array_meta_release(mt);

  app->stat.field_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_field_io += 1;
}

void
vm_field_energy_local(gkyl_vlasov_app *app, struct vm_field *field, double energy[6])
{
  vm_field_energy_local_of(app, field, field->em, energy);
}

void
vm_field_energy_local_of(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em, double energy[6]
)
{
  if (field->is_mapped) {
    // On the grid mapped by mapc2p the integrals of E_i^2 and B_i^2 over the physical volume are
    // those of the evolved fields (times the Jacobian of the map) times the fields without the
    // Jacobian, over the computational volume: the quadratic form that the central flux
    // conserves.
    gkyl_dg_maxwell_divide_map_jac(&app->basis, &app->local, field->node_geom, em, field->em_no_J);
    for (int i = 0; i < 6; ++i) {
      gkyl_dg_calc_prod_op_range(
        app->basis, i, field->em_energy, i, field->em_no_J, i, em, app->local
      );
    }
  } else {
    for (int i = 0; i < 6; ++i) {
      gkyl_dg_calc_l2_range(&app->basis, i, field->em_energy, i, em, app->local);
    }
  }
  gkyl_array_scale_range(field->em_energy, app->grid.cellVolume, &app->local);
  // The excised cells that hold a state (a fixed-function boundary condition on their surface)
  // are not part of the domain.
  if (app->vm_geom->excision_live_dev) {
    gkyl_array_scale_by_cell(field->em_energy, app->vm_geom->excision_live_dev);
  }
  // The field stores J*E, J*B, so the L2 carries J^2 while the (computational)
  // cellVolume under-counts the physical volume by J; the net is one extra factor
  // of J. Divide it out so the energy is the physical int J E^2, int J B^2
  // (= int E^2, B^2 dx_phys). Identity map => J=1 => unchanged.
  if (field->weight_by_pos_jacob ||
      (field->field_id == GKYL_FIELD_GR_D_B && !app->pos_map->is_identity)) {
    gkyl_vlasov_position_map_divide_jacobpos_conf(
      app->pos_map, &app->local, field->em_energy->ncomp, field->em_energy, field->em_energy
    );
  }

  if (app->use_gpu) {
    gkyl_array_reduce_range(field->em_energy_red, field->em_energy, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(energy, field->em_energy_red, sizeof(double[6]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(energy, field->em_energy, GKYL_SUM, &app->local);
  }
}

void
vm_field_calc_energy(
  gkyl_vlasov_app *app, double tm, struct vm_field *field, const struct gkyl_array *fin[]
)
{
  struct timespec wst = gkyl_wall_clock();

  double energy[6] = {0.0};
  vm_field_energy_local(app, field, energy);

  double energy_global[6] = {0.0};
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 6, energy, energy_global);
  // The energies (epsilon0/2) int E_i^2 and (1/(2 mu0)) int B_i^2.
  for (int i = 0; i < 3; ++i) {
    energy_global[i] *= 0.5 * field->info.epsilon0;
    energy_global[3 + i] *= 0.5 / field->info.mu0;
  }

  gkyl_dynvec_append(field->integ_energy, tm, energy_global);

  app->stat.field_diag_calc_tm += gkyl_time_diff_now_sec(wst);
}

void
vm_field_write_energy(gkyl_vlasov_app *app)
{
  struct timespec wst = gkyl_wall_clock();

  // Write out integrated field energy.
  const char *fmt = "%s-field-energy.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name);
  char fileNm[sz + 1]; // Ensures no buffer overflow.
  snprintf(fileNm, sizeof fileNm, fmt, app->name);

  int rank;
  gkyl_comm_get_rank(app->comm, &rank);

  if (rank == 0) {
    if (app->field->is_first_energy_write_call) {
      // Write to a new file (this ensure previous output is removed).
      gkyl_dynvec_write(app->field->integ_energy, fileNm);
      app->field->is_first_energy_write_call = false;
    } else {
      // Append to existing file.
      gkyl_dynvec_awrite(app->field->integ_energy, fileNm);
    }
  }
  gkyl_dynvec_clear(app->field->integ_energy);

  app->stat.n_field_diag_io += 1;
  app->stat.field_diag_io_tm += gkyl_time_diff_now_sec(wst);
}

struct gkyl_app_restart_status
vm_field_from_file(gkyl_vlasov_app *app, struct vm_field *field, const char *fname)
{
  struct gkyl_app_restart_status rstat = vlasov_header_from_file(app, fname);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    // Fixed-function field BCs are frozen from the initial conditions, so seed
    // those buffers before the local solution is overwritten by restart data.
    vm_field_apply_ic(app, field, 0, 0.0);

    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, field->em_host, fname);
    if (app->use_gpu) {
      gkyl_array_copy(field->em, field->em_host);
    }
    if (GKYL_ARRAY_RIO_SUCCESS == rstat.io_status) {
      // For GR, rescale the primitive fields to the evolved quantities by
      // multiplying by Jc.
      if (field->field_id == GKYL_FIELD_GR_D_B) {
        gkyl_array_copy(field->em_no_J, field->em_host);
        gkyl_dg_gr_maxwell_rescale_Jc(
          &app->basis, &app->local_ext, app->vm_geom->det_h, field->em_no_J, field->em, app->use_gpu
        );
        // On a mapped conf mesh the evolved field also carries the position-map
        // Jacobian; the file holds the physical fields.
        if (!app->pos_map->is_identity) {
          gkyl_vlasov_position_map_rescale_jacobpos_conf(
            app->pos_map, &app->local, field->em, field->em
          );
        }
      } else if (field->weight_by_pos_jacob) {
        // Restart files hold the physical E, B; rescale to the evolved J*E, J*B on
        // the interior (BCs re-fill the ghost cells below).
        gkyl_array_copy(field->em_no_J, field->em_host);
        gkyl_vlasov_position_map_rescale_jacobpos_conf(
          app->pos_map, &app->local, field->em_no_J, field->em
        );
      } else if (field->is_mapped) {
        // The evolved fields of the frame, from the restart file written with it.
        cstr fileNm_restart = cstr_from_fmt("%s-field_restart_%d.gkyl", app->name, rstat.frame);
        rstat.io_status = gkyl_comm_array_read(
          app->comm, &app->grid, &app->local, field->em_host, fileNm_restart.str
        );
        cstr_drop(&fileNm_restart);
        gkyl_array_copy(field->em, field->em_host);
      }

      vm_field_apply_bc(app, field, field->em);
    }
  }

  // Recompute the external EM field and applied current: they are not part of
  // the restart file, and the time-stepping loop only recomputes them when they
  // are time dependent. Since a quantity that is not evolving keeps its initial
  // value, pass 0.0 for it to guard against static inputs that were specified
  // as being time-dependent.
  vm_field_calc_ext_em(app, field, field->ext_em_evolve ? rstat.stime : 0.0);
  vm_field_calc_app_current(app, field, field->app_current_evolve ? rstat.stime : 0.0);

  if (field->has_bvar && rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    // b of the restart field (which includes the external field, so after it), over the
    // extended range (the reflecting walls of the species read it in the ghost cells)
    vm_field_calc_bvar(app, field, field->em);
  }

  return rstat;
}

// release resources for field
void
vm_field_release(const gkyl_vlasov_app *app, struct vm_field *f)
{
  if (f->stationary) {
    gkyl_gr_stationary_release(f->stationary);
  }
  gkyl_array_release(f->em);
  gkyl_array_release(f->em1);
  gkyl_array_release(f->emnew);
  if (f->weight_by_pos_jacob || f->is_mapped) {
    gkyl_array_release(f->em_no_J);
    gkyl_array_release(f->em_no_J_host);
  }
  if (f->dg_geom) {
    gkyl_dg_geom_release(f->dg_geom);
  }
  if (f->jacob) {
    gkyl_array_release(f->jacob);
  }
  gkyl_array_release(f->jacob_nodes);
  for (int d = 0; d < app->cdim; ++d) {
    if (f->wedge_lo[d]) {
      gkyl_dg_bc_wedge_release(f->wedge_lo[d]);
    }
    if (f->wedge_up[d]) {
      gkyl_dg_bc_wedge_release(f->wedge_up[d]);
    }
  }
  if (f->field_id == GKYL_FIELD_GR_D_B) {
    gkyl_array_release(f->em_no_J);
    gkyl_array_release(f->em_no_J_host);
    if (f->use_geom_sources) {
      gkyl_dg_gr_maxwell_geom_source_release(f->calc_geom_source);
      gkyl_array_release(f->geom_source);
    }
  }
  gkyl_array_release(f->em_host);
  gkyl_array_release(f->conf_flux_surf);
  gkyl_array_release(f->rate_surf);
  if (f->calc_flux_surf) {
    gkyl_dg_conf_flux_surf_release(f->calc_flux_surf);
    gkyl_dg_eqn_release(f->eqn_maxwell);
  }
  gkyl_dg_node_geom_release(f->node_geom);

  gkyl_array_release(f->bc_buffer);
  gkyl_array_release(f->cflrate);
  gkyl_array_release(f->em_energy);
  gkyl_dynvec_release(f->integ_energy);

  gkyl_array_release(f->sigma);
  if (f->has_sigma) {
    gkyl_dg_calc_resistive_layer_release(f->sigma_slvr);
  }

  gkyl_array_release(f->ext_em);
  if (f->has_ext_em) {
    gkyl_array_release(f->ext_em_host);
    gkyl_proj_on_basis_release(f->ext_em_proj);
  }
  gkyl_array_release(f->app_current);
  if (f->has_app_current) {
    gkyl_array_release(f->app_current_host);
    gkyl_proj_on_basis_release(f->app_current_proj);
  }
  if (f->has_bvar) {
    gkyl_array_release(f->tot_em);
    gkyl_array_release(f->bvar);
    gkyl_array_release(f->bvar_edge);
    gkyl_array_release(f->grad_b);
    gkyl_array_release(f->dt_em_no_J);
    gkyl_array_release(f->dtB_over_magB);
    gkyl_dg_calc_pkpm_bvar_release(f->calc_bvar);
  }

  gkyl_hyper_dg_release(f->slvr);

  if (f->limit_em) {
    gkyl_dg_calc_em_vars_release(f->calc_em_vars);
  }

  if (app->use_gpu) {
    gkyl_cu_free(f->omega_cfl);
    gkyl_cu_free(f->em_energy_red);
  } else {
    gkyl_free(f->omega_cfl);
  }

  if (f->use_ghost_current) {
    gkyl_array_release(f->ghost_current);
    if (app->use_gpu) {
      gkyl_cu_free(f->red_ghost_current);
    }
  }

  if (f->psi_damp) {
    gkyl_array_release(f->psi_damp);
  }
  if (f->em_open_held) {
    gkyl_array_release(f->em_open_held);
  }
  // Copy BCs are allocated by default. Need to free.
  for (int d = 0; d < app->cdim; ++d) {
    if (f->bc_buffer_lo_fixed[d]) {
      gkyl_array_release(f->bc_buffer_lo_fixed[d]);
    }
    if (f->bc_buffer_up_fixed[d]) {
      gkyl_array_release(f->bc_buffer_up_fixed[d]);
    }
    gkyl_bc_basic_release(f->bc_lo[d]);
    gkyl_bc_basic_release(f->bc_up[d]);
  }

  gkyl_free(f);
}
