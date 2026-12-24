#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_vlasov_priv.h>

#include <math.h>

// Whether a fluid is general relativistic: it takes the metric of the spacetime of the app with
// the records of the map of the grid (GR Euler, ultra-relativistic GR Euler and GR MHD).
static inline bool
vm_fluid_species_is_gr(enum gkyl_eqn_type eqn_type)
{
  return eqn_type == GKYL_EQN_GR_EULER || eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER ||
         eqn_type == GKYL_EQN_GR_MHD;
}

// Euler and isothermal Euler function pointers for primitive/auxiliary variables,
// including computing the flow velocity, u, from rhou and rho, and p, the pressure, from the
// energy in Euler (and just vth^2*rho in isothermal Euler), both at the interior Gauss-Legendre
// nodes, and also write method, release method, and method for calculating integrated quantities.
// Flow velocity and scalar pressure of a state, for the diagnostics and the output.
static void
vm_fluid_species_euler_calc_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid_phys
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_dg_calc_fluid_vars_advance(f->calc_fluid_vars, &app->local, fluid_phys, f->u, f->p);

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
}

// The same in a chart of flat space, where the momentum S_i of the state is covariant: the
// contravariant flow velocity u^i = gamma^ij S_j / rho and the pressure, with the inverse metric
// of the nodes.
static void
vm_fluid_species_euler_calc_prim_vars_chart(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid_phys
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_dg_calc_fluid_vars_advance_chart(f->calc_fluid_vars, &app->local, fluid_phys, f->u, f->p);

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
}

// The kernels of the stages compute the flow velocity and the pressure at their nodes: nothing is
// computed here (the diagnostics and the output compute their own).
static void
vm_fluid_species_euler_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
}

// Euler: the cell average of the total energy of the state.
static void
vm_fluid_species_euler_integrated_energy(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  gkyl_dg_calc_average_range(&app->basis, 6, f->integ_mom, 4, fluid, app->local);
}

// Isothermal Euler: the cell average of J ((1/2) rho u.u + v_t^2 rho ln rho), with the density rho
// of the physical state of the output and its weight J rho that of the state.
static void
vm_fluid_species_iso_euler_integrated_energy(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  gkyl_dg_calc_fluid_vars_iso_energy(
    f->calc_fluid_vars, &app->local, fluid, f->physical_out_func(app, f, fluid), f->integ_mom
  );
}

void
vm_fluid_species_integ_mom_sum_local(gkyl_vlasov_app *app, struct vm_fluid_species *f, double *avals)
{
  int ncomp = f->integ_mom->ncomp;
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals, f->red_integ_diag, sizeof(double[ncomp]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals, f->integ_mom, GKYL_SUM, &app->local);
  }
  for (int c = 0; c < ncomp; ++c) {
    avals[c] *= app->grid.cellVolume;
  }
}

// Euler and isothermal Euler: the energy of the species over the cells of this rank, the sum of
// the last two integrated quantities of vm_fluid_species_euler_calc_integrated.
static double
vm_fluid_species_euler_energy_local(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  double avals[7];
  f->integrated_energy_func(app, f, f->fluid);
  vm_fluid_species_integ_mom_sum_local(app, f, avals);
  return avals[6];
}

// Special relativistic Euler: the integral of tau over the physical cells of this rank, as
// vm_fluid_species_sr_euler_calc_integrated computes it (the evolved state carries the Jacobian
// of the map of the grid).
static double
vm_fluid_species_sr_euler_energy_local(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  double avals[5];
  gkyl_dg_calc_average_range(&app->basis, 4, f->integ_mom, 4, f->fluid, app->local);
  vm_fluid_species_integ_mom_sum_local(app, f, avals);
  return avals[4];
}

// Ten-moment: half the trace of the integral of the second moment P_ij + rho u_i u_j over the
// physical cells of this rank, from the integrated quantities of
// vm_fluid_species_ten_moment_calc_integrated (the evolved state carries the Jacobian of the map
// of the grid).
static double
vm_fluid_species_ten_moment_energy_local(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  double avals[10];
  const int diag[3] = {4, 7, 9};
  for (int d = 0; d < 3; ++d) {
    gkyl_dg_calc_average_range(&app->basis, diag[d], f->integ_mom, diag[d], f->fluid, app->local);
  }
  vm_fluid_species_integ_mom_sum_local(app, f, avals);
  return 0.5 * (avals[4] + avals[7] + avals[9]);
}

// Euler and isothermal Euler integrated quantities of the physical state over the physical cells:
// [rho, rho u_x, rho u_y, rho u_z, (1/2) rho u.u, e], with u.u the weak product of the flow and
// its momentum, and e the energy minus (1/2) rho u.u: the internal energy E - (1/2) rho u.u of
// Euler, the isothermal free energy v_t^2 rho ln rho of isothermal Euler. The columns add up to
// the energy of the species. The state is J times the physical state: its flow velocity is that of
// the physical state and its pressure J times the pressure, so the cell integrals of the state are
// those over the physical cells. In a chart of flat space J carries the volume element sqrt(gamma)
// of the chart and the momentum columns are the integrals of the covariant components S_i (for the
// angle of the chart, the angular momentum about its axis).
static void
vm_fluid_species_euler_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  double avals_fluid[7], avals_fluid_global[7];
  gkyl_array_clear(f->integ_mom, 0.0);
  f->out_prim_vars_func(app, f, f->fluid);
  // Components 0-5: rho, rho u_x, rho u_y, rho u_z, rho u.u, p; component 6: the energy.
  gkyl_dg_calc_fluid_integrated_vars(
    f->calc_fluid_vars, &app->local, f->fluid, f->u, f->p, f->integ_mom
  );
  f->integrated_energy_func(app, f, f->fluid);
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[7]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }

  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 7, avals_fluid, avals_fluid_global);
  double out[6];
  for (int c = 0; c < 4; ++c) {
    out[c] = avals_fluid_global[c];
  }
  out[4] = 0.5 * avals_fluid_global[4];
  out[5] = avals_fluid_global[6] - out[4];
  gkyl_dynvec_append(f->integ_diag, tm, out);
}

static void
vm_fluid_species_euler_write(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  const char *fmt = "%s-%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, f->name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, f->name, frame);

  // The state of the file (without the Jacobian of the position map or of the mapping mapc2p; in
  // a chart, with the volume element of the chart), copied to the host.
  const struct gkyl_array *fluid_out = f->written_func(app, f, f->fluid);
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid_out);
    fluid_out = f->fluid_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, fluid_out, fileNm);

  if (f->is_mapped) {
    // The evolved state of the frame, read by a restart (the state of the frame is its quotient by
    // the Jacobian of the map, node by node).
    cstr fileNm_restart = cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, f->name, frame);
    if (app->use_gpu) {
      gkyl_array_copy(f->fluid_host, f->fluid);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm_restart.str);
    cstr_drop(&fileNm_restart);
  }

  // Also write out the primitive variables (u, p) of the physical state
  f->out_prim_vars_func(app, f, f->physical_out_func(app, f, f->fluid));
  const char *fmt_prim = "%s-%s_prim_vars_%d.gkyl";
  int sz_prim = gkyl_calc_strlen(fmt_prim, app->name, f->name, frame);
  char fileNm_prim[sz_prim + 1]; // ensures no buffer overflow
  snprintf(fileNm_prim, sizeof fileNm_prim, fmt_prim, app->name, f->name, frame);

  // copy data to single array and then from device to host (if on GPUs) before writing it out
  gkyl_array_set_offset(f->prim_vars, 1.0, f->u, 0);
  gkyl_array_set_offset(f->prim_vars, 1.0, f->p, 3 * app->basis.num_basis);
  if (app->use_gpu) {
    gkyl_array_copy(f->prim_vars_host, f->prim_vars);
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->prim_vars_host, fileNm_prim);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_euler_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->u);
  gkyl_array_release(f->p);
  gkyl_array_release(f->prim_vars);
  gkyl_array_release(f->prim_vars_host);
  gkyl_dg_calc_fluid_vars_release(f->calc_fluid_vars);
  gkyl_dg_eqn_release(f->wall_eqn);
  gkyl_array_release(f->wall_flux_int);
  if (app->use_gpu) {
    gkyl_cu_free(f->red_wall_flux);
  } else {
    gkyl_free(f->red_wall_flux);
  }
}

// Positivity limiter of an Euler-family fluid.
static void
vm_fluid_species_euler_positivity(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *fluid
)
{
  gkyl_dg_fluid_limiter_positivity(f->limiter, &app->local, fluid, 0);
}

// No positivity limiter (advection, canonical-PB and static fluids).
static void
vm_fluid_species_no_positivity(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *fluid
)
{
}

// Limiters of an Euler-family fluid: with limit_fluid the characteristic slope limiter, then the
// positivity limiter (last, so that its guarantee holds), then the boundary conditions.
static void
vm_fluid_species_euler_limiter(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *fluid
)
{
  struct timespec tm = gkyl_wall_clock();

  if (f->info.limit_fluid) {
    gkyl_dg_fluid_limiter_slope(f->limiter, &app->local, f->num_lim_ghost, f->lim_ghost, fluid);
  }
  f->positivity_func(app, f, fluid);

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);

  // Apply boundary conditions after limiting solution
  vm_fluid_species_apply_bc(app, f, fluid);
}

// The advection and canonical-PB fluids have no slope limiter.
static void
vm_fluid_species_no_limiter(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *fluid
)
{
}

// Initialize the necessary pieces to solve Euler's or isothermal Euler's equations with DG.
static void
vm_fluid_species_euler_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: Euler and isothermal Euler fluid species need polyOrder = 1.");
  }

  // allocate array to store fluid velocity (ux, uy, uz) and pressure
  // For isothermal Euler, p : (vth^2*rho)
  // For Euler, p : (gamma - 1)*(E - 1/2 rho u^2)
  f->u = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  f->p = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  // Combined (u, p) primitive variables array for I/O.
  f->prim_vars = mkarr(app->use_gpu, 4 * app->basis.num_basis, app->local_ext.volume);
  f->prim_vars_host = app->use_gpu ? mkarr(false, 4 * app->basis.num_basis, app->local_ext.volume) :
                                     gkyl_array_acquire(f->prim_vars);

  // updater for computing fluid variables: flow velocity and pressure
  // also stores kernels for computing source terms, integrated variables
  f->calc_fluid_vars = gkyl_dg_calc_fluid_vars_inew(&(struct gkyl_dg_calc_fluid_vars_inp){
    .wv_eqn = f->equation,
    .cbasis = &app->basis,
    .records = f->is_mapped ? f->map_records : 0,
    .use_gpu = app->use_gpu,
  });

  // The solver reads the records of the geometry of the grid. The faces of the edges this rank
  // holds with a flux boundary condition take its flux.
  struct gkyl_dg_euler_auxfields aux_inp = {.records = f->map_records};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * app->cdim; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);
  f->wall_eqn = gkyl_dg_updater_fluid_acquire_eqn(f->advect_slvr);
  f->wall_flux_int = mkarr(app->use_gpu, f->num_equations, app->local_ext.volume);
  gkyl_array_clear(f->wall_flux_int, 0.0);
  f->red_wall_flux = app->use_gpu ? gkyl_cu_malloc(sizeof(double[5])) :
                                    gkyl_malloc(sizeof(double[5]));

  // Cell integrals of rho, rho u_x, rho u_y, rho u_z, rho u.u, p and the energy, which give the
  // six integrated quantities of vm_fluid_species_euler_calc_integrated.
  f->integ_mom = mkarr(app->use_gpu, 7, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[7]));
  }
  f->integrated_energy_func = f->eqn_type == GKYL_EQN_ISO_EULER ?
                                vm_fluid_species_iso_euler_integrated_energy :
                                vm_fluid_species_euler_integrated_energy;
  f->energy_local_func = vm_fluid_species_euler_energy_local;
  // allocate dynamic-vector to store all-reduced integrated moments
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 6);
  f->is_first_integ_write_call = true;

  f->out_prim_vars_func = f->is_chart ? vm_fluid_species_euler_calc_prim_vars_chart :
                                        vm_fluid_species_euler_calc_prim_vars;
  f->prim_vars_func = vm_fluid_species_euler_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_euler_calc_integrated;
  f->write_func = vm_fluid_species_euler_write;
  f->release_func = vm_fluid_species_euler_release;
}

// SR Euler: the primitive variables at the interior Gauss-Legendre nodes of every cell (one
// recovery per node, read by the volume term of the stage), the integrated conserved quantities,
// output, release and the vertex positivity limiter.
static void
vm_fluid_species_sr_euler_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_dg_calc_sr_fluid_vars_advance(f->calc_sr_fluid_vars, &app->local, fluid, f->sr_prim);

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
}

static void
vm_fluid_species_sr_euler_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  // The integrals of the conserved quantities D, S_x, S_y, S_z and tau over the physical cells: the
  // evolved state carries the Jacobian of the map of the grid.
  double avals_fluid[5], avals_fluid_global[5];
  for (int m = 0; m < 5; ++m) {
    gkyl_dg_calc_average_range(&app->basis, m, f->integ_mom, m, f->fluid, app->local);
  }
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[5]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }

  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 5, avals_fluid, avals_fluid_global);
  gkyl_dynvec_append(f->integ_diag, tm, avals_fluid_global);
}

static void
vm_fluid_species_sr_euler_write(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame
)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  // The state of the file (without the Jacobian of the position map or of the mapping mapc2p),
  // copied to the host.
  cstr fileNm = cstr_from_fmt("%s-%s_%d.gkyl", app->name, f->name, frame);
  const struct gkyl_array *fluid_phys = f->written_func(app, f, f->fluid);
  const struct gkyl_array *fluid_out = fluid_phys;
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid_phys);
    fluid_out = f->fluid_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, fluid_out, fileNm.str);
  cstr_drop(&fileNm);

  if (f->is_mapped) {
    // The evolved state of the frame, read by a restart (the state of the frame is its quotient by
    // the Jacobian of the map, node by node).
    cstr fileNm_restart = cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, f->name, frame);
    if (app->use_gpu) {
      gkyl_array_copy(f->fluid_host, f->fluid);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm_restart.str);
    cstr_drop(&fileNm_restart);
  }

  // The primitive variables [rho, v_x, v_y, v_z, p] of the physical state, copied to the host.
  gkyl_dg_calc_sr_fluid_vars_prim_out(
    f->calc_sr_fluid_vars, &app->local, fluid_phys, f->sr_prim_out
  );
  if (app->use_gpu) {
    gkyl_array_copy(f->sr_prim_out_host, f->sr_prim_out);
  }
  cstr fileNm_prim = cstr_from_fmt("%s-%s_prim_vars_%d.gkyl", app->name, f->name, frame);
  gkyl_comm_array_write(
    app->comm, &app->grid, &app->local, mt, f->sr_prim_out_host, fileNm_prim.str
  );
  cstr_drop(&fileNm_prim);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_sr_euler_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->sr_prim);
  gkyl_array_release(f->sr_prim_out);
  gkyl_array_release(f->sr_prim_out_host);
  gkyl_dg_calc_sr_fluid_vars_release(f->calc_sr_fluid_vars);
}

// Initialize the necessary pieces to solve the special relativistic Euler equations with DG
// (polynomial order 1).
static void
vm_fluid_species_sr_euler_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: SR Euler fluid species need polyOrder = 1.");
  }

  int nb = app->basis.num_basis;
  f->sr_prim = mkarr(app->use_gpu, 5 * nb, app->local_ext.volume);
  f->sr_prim_out = mkarr(app->use_gpu, 5 * nb, app->local_ext.volume);
  f->sr_prim_out_host = app->use_gpu ? mkarr(false, 5 * nb, app->local_ext.volume) :
                                       gkyl_array_acquire(f->sr_prim_out);
  f->calc_sr_fluid_vars = gkyl_dg_calc_sr_fluid_vars_inew(&(struct gkyl_dg_calc_sr_fluid_vars_inp){
    .wv_eqn = f->equation,
    .cbasis = &app->basis,
    .records = f->map_records,
    .use_gpu = app->use_gpu,
  });

  // The solver reads the records of the geometry of the grid. The faces of the edges this rank
  // holds with a flux boundary condition take its flux.
  struct gkyl_dg_sr_euler_auxfields aux_inp = {.records = f->map_records, .prim = f->sr_prim};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * app->cdim; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);

  // Integrated quantities: D, S_x, S_y, S_z, tau.
  f->integ_mom = mkarr(app->use_gpu, 5, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[5]));
  }
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 5);
  f->is_first_integ_write_call = true;

  f->prim_vars_func = vm_fluid_species_sr_euler_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_sr_euler_calc_integrated;
  f->energy_local_func = vm_fluid_species_sr_euler_energy_local;
  f->write_func = vm_fluid_species_sr_euler_write;
  f->release_func = vm_fluid_species_sr_euler_release;
}

// No source of the equation in the RHS (every fluid but MHD).
static void
vm_fluid_species_rhs_eqn_source_none(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
  struct gkyl_array *rhs
)
{
}

// Nothing at the start of a stage (every fluid but MHD).
static void
vm_fluid_species_stage_start_none(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, int stage, const struct gkyl_array *fluid
)
{
}

void
vm_fluid_species_stage_start(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, int stage,
  const struct gkyl_array *fluid
)
{
  fluid_species->stage_start_func(app, fluid_species, stage, fluid);
}

// Newtonian and SR MHD: the primitive variables at the interior Gauss-Legendre nodes (SR MHD, read
// by the volume term of the stage), the speed c_h of the GLM correction of each step, the damping of
// psi, output, integrated quantities and release.
static void
vm_fluid_species_mhd_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  // The volume term of Newtonian MHD takes the state alone.
}

static void
vm_fluid_species_sr_mhd_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_dg_calc_mhd_vars_advance(f->calc_mhd_vars, &app->local, fluid, f->sr_mhd_prim);

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
}

// Largest value of the speed bounds of the cells (mhd_speed) over the domain (all ranks).
static double
vm_fluid_species_mhd_speed_reduce(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  double smax_local[1], smax[1];
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_mhd_speed, f->mhd_speed, GKYL_MAX, &app->local);
    gkyl_cu_memcpy(smax_local, f->red_mhd_speed, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(smax_local, f->mhd_speed, GKYL_MAX, &app->local);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, smax_local, smax);
  return smax[0];
}

// Bound of the largest MHD speed of a state over the domain (all ranks), without c_h.
static double
vm_fluid_species_mhd_max_speed(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  gkyl_dg_calc_mhd_vars_max_speed(f->calc_mhd_vars, &app->local, fluid, f->mhd_speed);
  return vm_fluid_species_mhd_speed_reduce(app, f);
}

// Start of a stage: with an adaptive c_h the first stage of a step sets c_h of the step (the same
// in its three stages) to the largest MHD speed of the state at its start.
static void
vm_fluid_species_mhd_stage_start(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, int stage, const struct gkyl_array *fluid
)
{
  if (stage == 1 && f->glm_ch_adaptive) {
    struct timespec tm = gkyl_wall_clock();
    double ch = vm_fluid_species_mhd_max_speed(app, f, fluid);
    f->mhd_set_glm_ch_func(f->mhd_eqn, ch);
    gkyl_wv_mhd_set_glm_ch(f->equation, ch);
    app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
  }
}

// Source of the equation object: the damping of psi at the rate alpha c_h/dx_min
// (gkyl_dg_calc_mhd_vars_eqn_source).
static void
vm_fluid_species_mhd_rhs_source(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
  struct gkyl_array *rhs
)
{
  gkyl_dg_calc_mhd_vars_eqn_source(f->calc_mhd_vars, &app->local, fluid, rhs);
}

static void
vm_fluid_species_mhd_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  // The integrals of the nine conserved quantities over the physical cells: the cell averages of
  // the evolved state, J times the physical state, times the computational cell volume.
  double avals_fluid[9], avals_fluid_global[9];
  for (int m = 0; m < 9; ++m) {
    gkyl_dg_calc_average_range(&app->basis, m, f->integ_mom, m, f->fluid, app->local);
  }
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[9]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }

  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 9, avals_fluid, avals_fluid_global);
  gkyl_dynvec_append(f->integ_diag, tm, avals_fluid_global);
}

static void
vm_fluid_species_mhd_write(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  // The physical state (without the Jacobian of the map), copied to the host.
  cstr fileNm = cstr_from_fmt("%s-%s_%d.gkyl", app->name, f->name, frame);
  const struct gkyl_array *fluid_phys = f->written_func(app, f, f->fluid);
  const struct gkyl_array *fluid_out = fluid_phys;
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid_phys);
    fluid_out = f->fluid_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, fluid_out, fileNm.str);
  cstr_drop(&fileNm);

  if (f->is_mapped) {
    // The evolved state of the frame, read by a restart (the state of the frame is its quotient by
    // the Jacobian of the map, node by node).
    cstr fileNm_restart = cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, f->name, frame);
    if (app->use_gpu) {
      gkyl_array_copy(f->fluid_host, f->fluid);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm_restart.str);
    cstr_drop(&fileNm_restart);
  }

  // The primitive variables [rho, u_x, u_y, u_z, p] of the physical state, copied to the host.
  gkyl_dg_calc_mhd_vars_prim_out(f->calc_mhd_vars, &app->local, fluid_phys, f->mhd_prim_out);
  if (app->use_gpu) {
    gkyl_array_copy(f->mhd_prim_out_host, f->mhd_prim_out);
  }
  cstr fileNm_prim = cstr_from_fmt("%s-%s_prim_vars_%d.gkyl", app->name, f->name, frame);
  gkyl_comm_array_write(
    app->comm, &app->grid, &app->local, mt, f->mhd_prim_out_host, fileNm_prim.str
  );
  cstr_drop(&fileNm_prim);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_mhd_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  if (f->sr_mhd_prim) {
    gkyl_array_release(f->sr_mhd_prim);
  }
  gkyl_array_release(f->mhd_prim_out);
  gkyl_array_release(f->mhd_prim_out_host);
  gkyl_array_release(f->mhd_speed);
  if (app->use_gpu) {
    gkyl_cu_free(f->red_mhd_speed);
  } else {
    gkyl_free(f->red_mhd_speed);
  }
  gkyl_dg_calc_mhd_vars_release(f->calc_mhd_vars);
  gkyl_dg_eqn_release(f->mhd_eqn);
}

// The ten-moment equations: output (the state and the primitive variables), integrated quantities
// and release. The volume term reads the state at the nodes itself, and the sources of the
// pressure tensor are those of the implicit source step (vm_fluid_em_coupling.c).
static void
vm_fluid_species_ten_moment_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
}

static void
vm_fluid_species_ten_moment_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  // The integrals of the ten conserved quantities over the physical cells: the cell averages of
  // the evolved state, J times the physical state, times the computational cell volume.
  double avals_fluid[10], avals_fluid_global[10];
  for (int m = 0; m < 10; ++m) {
    gkyl_dg_calc_average_range(&app->basis, m, f->integ_mom, m, f->fluid, app->local);
  }
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[10]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }

  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 10, avals_fluid, avals_fluid_global);
  gkyl_dynvec_append(f->integ_diag, tm, avals_fluid_global);
}

static void
vm_fluid_species_ten_moment_write(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame
)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  // The physical state (without the Jacobian of the map), copied to the host.
  cstr fileNm = cstr_from_fmt("%s-%s_%d.gkyl", app->name, f->name, frame);
  const struct gkyl_array *fluid_phys = f->written_func(app, f, f->fluid);
  const struct gkyl_array *fluid_out = fluid_phys;
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid_phys);
    fluid_out = f->fluid_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, fluid_out, fileNm.str);
  cstr_drop(&fileNm);

  if (f->is_mapped) {
    // The evolved state of the frame, read by a restart (the state of the frame is its quotient by
    // the Jacobian of the map, node by node).
    cstr fileNm_restart = cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, f->name, frame);
    if (app->use_gpu) {
      gkyl_array_copy(f->fluid_host, f->fluid);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm_restart.str);
    cstr_drop(&fileNm_restart);
  }

  // The primitive variables [rho, u_x, u_y, u_z, p_xx, p_xy, p_xz, p_yy, p_yz, p_zz] of the
  // physical state, copied to the host.
  gkyl_dg_calc_ten_moment_vars_prim_out(
    f->calc_ten_moment_vars, &app->local, fluid_phys, f->ten_moment_prim_out
  );
  if (app->use_gpu) {
    gkyl_array_copy(f->ten_moment_prim_out_host, f->ten_moment_prim_out);
  }
  cstr fileNm_prim = cstr_from_fmt("%s-%s_prim_vars_%d.gkyl", app->name, f->name, frame);
  gkyl_comm_array_write(
    app->comm, &app->grid, &app->local, mt, f->ten_moment_prim_out_host, fileNm_prim.str
  );
  cstr_drop(&fileNm_prim);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_ten_moment_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->ten_moment_prim_out);
  gkyl_array_release(f->ten_moment_prim_out_host);
  gkyl_dg_calc_ten_moment_vars_release(f->calc_ten_moment_vars);
}

// Initialize the necessary pieces to solve the ten-moment equations with DG (polynomial order 1)
// on the identity map or a position map. The closure (the relaxation of p to isotropy at the rate
// k0 sqrt(tr(p)/(3 rho))) and the rotation of p in the magnetic field are sources of the implicit
// source step at the nodes (vm_fluid_em_coupling.c), with the Lorentz force of a charged species;
// the stages of the transport step take no source.
static void
vm_fluid_species_ten_moment_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: ten-moment fluid species need polyOrder = 1.");
  }
  if (f->info.diffusion.D || f->info.diffusion.Dij) {
    gkyl_exit("vm_fluid_species: ten-moment fluid species take no diffusion.");
  }
  // The closure of the DG species is the relaxation to isotropy at the rate k0 sqrt(tr(p)/(3 rho)):
  // the gradient-based and learned closures of the heat flux are those of the finite-volume
  // solver.
  if (gkyl_wv_ten_moment_use_grad_closure(f->equation) ||
      gkyl_wv_ten_moment_use_nn_closure(f->equation)) {
    gkyl_exit("vm_fluid_species: ten-moment fluid species take the closure of the relaxation to "
              "isotropy (k0) alone: use_grad_closure and use_nn_closure are not supported.");
  }
  for (int d = 0; d < app->cdim; ++d) {
    if (!(f->lower_bc[d] == GKYL_SPECIES_COPY || f->lower_bc[d] == GKYL_SPECIES_REFLECT ||
          f->lower_bc[d] == GKYL_SPECIES_FIXED_FUNC) ||
        !(f->upper_bc[d] == GKYL_SPECIES_COPY || f->upper_bc[d] == GKYL_SPECIES_REFLECT ||
          f->upper_bc[d] == GKYL_SPECIES_FIXED_FUNC)) {
      gkyl_exit("vm_fluid_species: the physical edges of a ten-moment fluid species take "
                "GKYL_SPECIES_COPY, GKYL_SPECIES_REFLECT or GKYL_SPECIES_FIXED_FUNC.");
    }
  }
  // The sources of the second moment are those of the implicit source step: the stages have no
  // explicit Lorentz force, applied acceleration or other source of a ten-moment fluid.
  if (app->use_explicit_sources) {
    gkyl_exit("vm_fluid_species: ten-moment fluid species take their sources (the Lorentz force, "
              "the rotation of the pressure tensor and its relaxation to isotropy) in the implicit "
              "source step: use_explicit_sources is not supported.");
  }
  if (f->info.source.source_id || f->info.collisions.num_cross_collisions > 0 ||
      f->info.is_static) {
    gkyl_exit("vm_fluid_species: ten-moment fluid species take no source and no collisions, and "
              "are not static (deferred: their contributions to the second moment).");
  }

  int nb = app->basis.num_basis;
  f->ten_moment_prim_out = mkarr(app->use_gpu, 10 * nb, app->local_ext.volume);
  f->ten_moment_prim_out_host = app->use_gpu ? mkarr(false, 10 * nb, app->local_ext.volume) :
                                               gkyl_array_acquire(f->ten_moment_prim_out);
  f->calc_ten_moment_vars =
    gkyl_dg_calc_ten_moment_vars_inew(&(struct gkyl_dg_calc_ten_moment_vars_inp){
      .wv_eqn = f->equation,
      .cbasis = &app->basis,
      .use_gpu = app->use_gpu,
    });
  f->ten_moment_k0 = gkyl_wv_ten_moment_k0(f->equation);

  // The solver takes the evolved state with the records of the map, and the flux boundary
  // conditions of the edges.
  struct gkyl_dg_ten_moment_auxfields aux_inp = {.records = f->map_records};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);

  // Integrated quantities: the ten conserved quantities.
  f->integ_mom = mkarr(app->use_gpu, 10, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[10]));
  }
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 10);
  f->is_first_integ_write_call = true;

  f->prim_vars_func = vm_fluid_species_ten_moment_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_ten_moment_calc_integrated;
  f->energy_local_func = vm_fluid_species_ten_moment_energy_local;
  f->write_func = vm_fluid_species_ten_moment_write;
  f->release_func = vm_fluid_species_ten_moment_release;
}

// Smallest physical cell size of the grid over all ranks: the computational size times the
// position-map Jacobian, the smallest over the local cells and the directions.
static double
vm_fluid_species_dx_min(const gkyl_vlasov_app *app)
{
  double dx_min = DBL_MAX;
  for (int d = 0; d < app->cdim; ++d) {
    dx_min = fmin(dx_min, app->grid.dx[d]);
  }
  if (!app->pos_map->is_identity) {
    dx_min = DBL_MAX;
    int np = app->poly_order + 1;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &app->local);
    while (gkyl_range_iter_next(&iter)) {
      const double *jac =
        gkyl_array_cfetch(app->pos_map->jacob_pos_host, gkyl_range_idx(&app->local_ext, iter.idx));
      for (int d = 0; d < app->cdim; ++d) {
        dx_min = fmin(dx_min, jac[d * np] * app->grid.dx[d]);
      }
    }
  }
  double dx_min_global = dx_min;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &dx_min, &dx_min_global);
  return dx_min_global;
}

// Initialize the necessary pieces to solve the Newtonian or special relativistic ideal MHD
// equations with DG (polynomial order 1), with the GLM correction or no divergence scheme. With
// glm_ch = 0 in the equation object c_h of each step is the largest MHD speed of the domain at the
// start of the step; the damping of psi is a source of the RHS with the rate alpha c_h/dx_min.
static void
vm_fluid_species_mhd_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: MHD fluid species need polyOrder = 1.");
  }
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(f->equation);
  if (divb == GKYL_MHD_DIVB_EIGHT_WAVES) {
    gkyl_exit("vm_fluid_species: MHD fluid species take the GLM correction "
              "(GKYL_MHD_DIVB_GLM) or no divergence scheme (GKYL_MHD_DIVB_NONE); the eight-wave "
              "scheme is a finite-volume scheme.");
  }
  if (app->has_field || f->info.diffusion.D || f->info.diffusion.Dij) {
    gkyl_exit("vm_fluid_species: MHD fluid species take no field and no diffusion.");
  }

  int nb = app->basis.num_basis;
  bool is_sr = f->eqn_type == GKYL_EQN_SR_MHD;
  f->sr_mhd_prim = is_sr ? mkarr(app->use_gpu, 5 * nb, app->local_ext.volume) : 0;
  f->mhd_prim_out = mkarr(app->use_gpu, 5 * nb, app->local_ext.volume);
  f->mhd_prim_out_host = app->use_gpu ? mkarr(false, 5 * nb, app->local_ext.volume) :
                                        gkyl_array_acquire(f->mhd_prim_out);
  f->mhd_speed = mkarr(app->use_gpu, 1, app->local_ext.volume);
  f->red_mhd_speed = app->use_gpu ? gkyl_cu_malloc(sizeof(double)) : gkyl_malloc(sizeof(double));
  f->calc_mhd_vars = gkyl_dg_calc_mhd_vars_inew(&(struct gkyl_dg_calc_mhd_vars_inp){
    .wv_eqn = f->equation,
    .cbasis = &app->basis,
    .records = f->map_records,
    .use_gpu = app->use_gpu,
  });

  // The solver reads the records of the geometry of the grid. The faces of the edges this rank
  // holds with a flux boundary condition take its flux.
  struct gkyl_dg_mhd_auxfields aux_inp = {.records = f->map_records};
  struct gkyl_dg_sr_mhd_auxfields sr_aux_inp = {.records = f->map_records, .prim = f->sr_mhd_prim};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = is_sr ? (void *)&sr_aux_inp : (void *)&aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * app->cdim; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);
  f->mhd_eqn = gkyl_dg_updater_fluid_acquire_eqn(f->advect_slvr);
  f->mhd_set_glm_ch_func = is_sr ? gkyl_dg_sr_mhd_set_glm_ch : gkyl_dg_mhd_set_glm_ch;

  bool is_glm = divb == GKYL_MHD_DIVB_GLM;
  f->glm_ch_adaptive = is_glm && gkyl_wv_mhd_glm_ch_is_adaptive(f->equation);
  f->glm_alpha = is_glm ? gkyl_wv_mhd_glm_alpha(f->equation) : 0.0;
  f->glm_dx_min = vm_fluid_species_dx_min(app);
  gkyl_wv_mhd_set_glm_dx_damp(f->equation, f->glm_dx_min);
  if (f->glm_alpha > 0.0) {
    f->rhs_eqn_source_func = vm_fluid_species_mhd_rhs_source;
  }
  f->stage_start_func = vm_fluid_species_mhd_stage_start;

  // Integrated quantities: the nine conserved quantities.
  f->integ_mom = mkarr(app->use_gpu, 9, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[9]));
  }
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 9);
  f->is_first_integ_write_call = true;

  f->prim_vars_func = is_sr ? vm_fluid_species_sr_mhd_prim_vars : vm_fluid_species_mhd_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_mhd_calc_integrated;
  f->write_func = vm_fluid_species_mhd_write;
  f->release_func = vm_fluid_species_mhd_release;
}

// SR Euler of an ultra-relativistic gas: the primitive variables at the interior Gauss-Legendre
// nodes of every cell (one recovery per node, read by the volume term of the stage), the integrated
// conserved quantities, output and release.
static void
vm_fluid_species_sr_ultra_rel_euler_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(
    f->calc_sr_ultra_rel_fluid_vars, &app->local, fluid, f->sr_ultra_rel_prim
  );

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
}

static void
vm_fluid_species_sr_ultra_rel_euler_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  // The integrals of the conserved quantities E, S_x, S_y and S_z over the physical cells: the
  // evolved state carries the Jacobian of the map of the grid.
  double avals_fluid[4], avals_fluid_global[4];
  for (int m = 0; m < 4; ++m) {
    gkyl_dg_calc_average_range(&app->basis, m, f->integ_mom, m, f->fluid, app->local);
  }
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[4]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }

  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 4, avals_fluid, avals_fluid_global);
  gkyl_dynvec_append(f->integ_diag, tm, avals_fluid_global);
}

static void
vm_fluid_species_sr_ultra_rel_euler_write(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame
)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  // The state of the file (without the Jacobian of the position map or of the mapping mapc2p),
  // copied to the host.
  cstr fileNm = cstr_from_fmt("%s-%s_%d.gkyl", app->name, f->name, frame);
  const struct gkyl_array *fluid_phys = f->written_func(app, f, f->fluid);
  const struct gkyl_array *fluid_out = fluid_phys;
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid_phys);
    fluid_out = f->fluid_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, fluid_out, fileNm.str);
  cstr_drop(&fileNm);

  if (f->is_mapped) {
    // The evolved state of the frame, read by a restart (the state of the frame is its quotient by
    // the Jacobian of the map, node by node).
    cstr fileNm_restart = cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, f->name, frame);
    if (app->use_gpu) {
      gkyl_array_copy(f->fluid_host, f->fluid);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm_restart.str);
    cstr_drop(&fileNm_restart);
  }

  // The primitive variables [e, v_x, v_y, v_z] of the physical state, copied to the host.
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out(
    f->calc_sr_ultra_rel_fluid_vars, &app->local, fluid_phys, f->sr_ultra_rel_prim_out
  );
  if (app->use_gpu) {
    gkyl_array_copy(f->sr_ultra_rel_prim_out_host, f->sr_ultra_rel_prim_out);
  }
  cstr fileNm_prim = cstr_from_fmt("%s-%s_prim_vars_%d.gkyl", app->name, f->name, frame);
  gkyl_comm_array_write(
    app->comm, &app->grid, &app->local, mt, f->sr_ultra_rel_prim_out_host, fileNm_prim.str
  );
  cstr_drop(&fileNm_prim);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_sr_ultra_rel_euler_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->sr_ultra_rel_prim);
  gkyl_array_release(f->sr_ultra_rel_prim_out);
  gkyl_array_release(f->sr_ultra_rel_prim_out_host);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(f->calc_sr_ultra_rel_fluid_vars);
}

// Initialize the necessary pieces to solve the special relativistic Euler equations of an
// ultra-relativistic gas with DG. The kernels are those of polynomial order 1. The state has no
// rest-mass density, so the gas carries no charge density and no current: it is never coupled to
// a field.
static void
vm_fluid_species_sr_ultra_rel_euler_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: ultra-relativistic SR Euler fluid species need polyOrder = 1.");
  }
  if (app->has_field && f->charge != 0.0) {
    gkyl_exit(
      "vm_fluid_species: an ultra-relativistic SR Euler fluid cannot carry a charge (its state has no rest-mass density, so it has no charge density and no current)."
    );
  }
  if (f->info.is_static) {
    gkyl_exit(
      "vm_fluid_species: an ultra-relativistic SR Euler fluid cannot be static (nothing couples to its state)."
    );
  }

  int nb = app->basis.num_basis;
  f->sr_ultra_rel_prim = mkarr(app->use_gpu, 5 * nb, app->local_ext.volume);
  f->sr_ultra_rel_prim_out = mkarr(app->use_gpu, 4 * nb, app->local_ext.volume);
  f->sr_ultra_rel_prim_out_host = app->use_gpu ? mkarr(false, 4 * nb, app->local_ext.volume) :
                                                 gkyl_array_acquire(f->sr_ultra_rel_prim_out);
  f->calc_sr_ultra_rel_fluid_vars =
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
      .wv_eqn = f->equation,
      .cbasis = &app->basis,
      .records = f->map_records,
      .use_gpu = app->use_gpu,
    });

  // The solver reads the records of the geometry of the grid. The faces of the edges this rank
  // holds with a flux boundary condition take its flux.
  struct gkyl_dg_sr_ultra_rel_euler_auxfields aux_inp = {
    .records = f->map_records,
    .prim = f->sr_ultra_rel_prim,
  };
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * app->cdim; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);

  // Integrated quantities: E, S_x, S_y, S_z.
  f->integ_mom = mkarr(app->use_gpu, 4, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[4]));
  }
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 4);
  f->is_first_integ_write_call = true;

  f->prim_vars_func = vm_fluid_species_sr_ultra_rel_euler_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_sr_ultra_rel_euler_calc_integrated;
  f->write_func = vm_fluid_species_sr_ultra_rel_euler_write;
  f->release_func = vm_fluid_species_sr_ultra_rel_euler_release;
}

// GR Euler and ultra-relativistic GR Euler on the spacetime of the app: the primitive variables at
// the interior Gauss-Legendre nodes of every cell (one recovery per node in the frame of the node,
// read by the volume term of the stage), the integrated conserved quantities, output, release and
// the positivity limiter.
static void
vm_fluid_species_gr_euler_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_dg_calc_gr_fluid_vars_advance(f->calc_gr_fluid_vars, &app->local, fluid, f->gr_prim);

  app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
}

static void
vm_fluid_species_gr_euler_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  // The integrals over the physical cells of the components of the state,
  // sqrt(gamma) [D, S_x, S_y, S_z, tau], sqrt(gamma) [E, S_x, S_y, S_z] or
  // sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], and of the energy at infinity
  // sqrt(gamma) (alpha E - beta^i S_i), with E = tau + D for the gas with a rest-mass density and
  // MHD: the evolved state carries the Jacobian of the map of the grid.
  int num_integ = gkyl_dg_calc_gr_fluid_vars_num_integrated(f->calc_gr_fluid_vars);
  double avals_fluid[10], avals_fluid_global[10];
  gkyl_dg_calc_gr_fluid_vars_integrated(f->calc_gr_fluid_vars, &app->local, f->fluid, f->integ_mom);
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double) * num_integ, GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }

  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_SUM, num_integ, avals_fluid, avals_fluid_global
  );
  gkyl_dynvec_append(f->integ_diag, tm, avals_fluid_global);
}

static void
vm_fluid_species_gr_euler_write(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame
)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  // The state times sqrt(gamma), without the Jacobian of the position map or of the mapping mapc2p,
  // copied to the host.
  cstr fileNm = cstr_from_fmt("%s-%s_%d.gkyl", app->name, f->name, frame);
  const struct gkyl_array *fluid_phys = f->written_func(app, f, f->fluid);
  const struct gkyl_array *fluid_out = fluid_phys;
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid_phys);
    fluid_out = f->fluid_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, fluid_out, fileNm.str);
  cstr_drop(&fileNm);

  if (f->is_mapped) {
    // The evolved state of the frame, read by a restart (the state of the frame is its quotient by
    // the Jacobian of the map, node by node).
    cstr fileNm_restart = cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, f->name, frame);
    if (app->use_gpu) {
      gkyl_array_copy(f->fluid_host, f->fluid);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm_restart.str);
    cstr_drop(&fileNm_restart);
  }

  // The primitive variables without the factor sqrt(gamma): [rho, v^x, v^y, v^z, p] (also MHD), or
  // [e, v^x, v^y, v^z] for the ultra-relativistic gas, copied to the host.
  gkyl_dg_calc_gr_fluid_vars_prim_out(
    f->calc_gr_fluid_vars, &app->local, fluid_phys, f->gr_prim_out
  );
  if (app->use_gpu) {
    gkyl_array_copy(f->gr_prim_out_host, f->gr_prim_out);
  }
  cstr fileNm_prim = cstr_from_fmt("%s-%s_prim_vars_%d.gkyl", app->name, f->name, frame);
  gkyl_comm_array_write(
    app->comm, &app->grid, &app->local, mt, f->gr_prim_out_host, fileNm_prim.str
  );
  cstr_drop(&fileNm_prim);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_gr_euler_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->gr_prim);
  gkyl_array_release(f->gr_prim_out);
  gkyl_array_release(f->gr_prim_out_host);
  gkyl_dg_calc_gr_fluid_vars_release(f->calc_gr_fluid_vars);
}

// Check the reflecting edges this rank holds: walls at rest in the coordinates of the spacetime.
// Fundamental: in the frame of the Eulerian observer such a wall moves at shift/lenr along its
// normal, which is below the speed of light only where lenr > |shift|, outside of the horizons.
static void
vm_fluid_species_gr_euler_check_walls(
  const struct gkyl_vlasov_app *app, const struct vm_fluid_species *f
)
{
  const struct gkyl_dg_metric_records *rec = f->map_records;
  struct gkyl_array *face = gkyl_array_new(GKYL_USER, rec->face->esznc, rec->face->size);
  gkyl_array_copy(face, rec->face);
  int cdim = app->cdim;
  for (int e = 0; e < 2 * cdim; ++e) {
    if (f->flux_bc[e] != GKYL_DG_FLUID_FLUX_BC_REFLECT) {
      continue;
    }
    int d = e % cdim, is_upper = e / cdim;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, is_upper ? &app->upper_skin[d] : &app->lower_skin[d]);
    while (gkyl_range_iter_next(&iter)) {
      int idx[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx);
      idx[d] += is_upper; // the upper face of a cell is the lower face of the next
      const struct gkyl_gr_face_frame *frame = gkyl_dg_metric_records_face_frames(
        face, rec->stride, rec->num_surf_nodes, d, gkyl_range_idx(&app->local_ext, idx)
      );
      for (int s = 0; s < rec->num_surf_nodes; ++s) {
        if (!(frame[s].lenr > fabs(frame[s].shift[0]))) {
          gkyl_exit("vm_fluid_species: a reflecting edge of a general relativistic fluid is a wall "
                    "at rest in the coordinates of the spacetime, which must lie outside of the "
                    "horizons.");
        }
      }
    }
  }
  gkyl_array_release(face);
}

// The same for the surface of the excised cells where it is a wall (bc_excision
// GKYL_SPECIES_REFLECT): the faces between a live cell and an excised one.
static void
vm_fluid_species_gr_euler_check_excision_wall(
  const struct gkyl_vlasov_app *app, const struct vm_fluid_species *f
)
{
  struct gkyl_dg_array_mask *mask = app->vm_geom->excision_mask;
  bool is_wall = f->excision_flux_bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
  if (!mask || !is_wall) {
    return;
  }
  const struct gkyl_dg_metric_records *rec = f->map_records;
  struct gkyl_array *face = gkyl_array_new(GKYL_USER, rec->face->esznc, rec->face->size);
  gkyl_array_copy(face, rec->face);
  int cdim = app->cdim;
  // The faces of the local cells and the upper faces of the last ones: every cell of the range
  // extended by one cell upward owns its lower faces.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    for (int d = 0; d < cdim; ++d) {
      if (iter.idx[d] == app->local_ext.lower[d]) {
        continue;
      }
      int idx_l[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[d] -= 1;
      bool is_live = true, is_live_l = true;
      gkyl_dg_array_mask_eval_idx(mask, iter.idx, &is_live);
      gkyl_dg_array_mask_eval_idx(mask, idx_l, &is_live_l);
      if (is_live == is_live_l) {
        continue;
      }
      const struct gkyl_gr_face_frame *frame = gkyl_dg_metric_records_face_frames(
        face, rec->stride, rec->num_surf_nodes, d, gkyl_range_idx(&app->local_ext, iter.idx)
      );
      for (int s = 0; s < rec->num_surf_nodes; ++s) {
        if (!(frame[s].lenr > fabs(frame[s].shift[0]))) {
          gkyl_exit("vm_fluid_species: the surface of the excised cells of a general relativistic "
                    "fluid for which it is a wall (bc_excision GKYL_SPECIES_REFLECT) is at rest in "
                    "the coordinates of the spacetime, and must lie outside of the horizons.");
        }
      }
    }
  }
  gkyl_array_release(face);
}

// Initialize the necessary pieces to solve the general relativistic Euler equations (the gas with
// a rest-mass density or the ultra-relativistic gas) with DG on the spacetime of the app, with the
// records of the map of the grid in it (map_records). The kernels are those of polynomial order 1.
static void
vm_fluid_species_gr_euler_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (!app->vm_geom->spacetime) {
    gkyl_exit(
      "vm_fluid_species: GR Euler fluid species need the spacetime of the app (spacetime.metric)."
    );
  }
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: GR Euler fluid species need polyOrder = 1.");
  }
  // Deferred, not fundamental: the coupling to the GR Maxwell field needs the current of the
  // fluid in the densities of that solver and the Lorentz force in the node source.
  if (app->has_field && f->charge != 0.0) {
    gkyl_exit("vm_fluid_species: GR Euler fluid species cannot carry a charge.");
  }
  if (f->info.is_static) {
    gkyl_exit("vm_fluid_species: a GR Euler fluid cannot be static (nothing couples to its state)."
    );
  }

  vm_fluid_species_gr_euler_check_walls(app, f);
  vm_fluid_species_gr_euler_check_excision_wall(app, f);

  int nb = app->basis.num_basis;
  f->gr_prim = mkarr(app->use_gpu, 6 * nb, app->local_ext.volume);
  f->gr_prim_out = mkarr(app->use_gpu, f->num_equations * nb, app->local_ext.volume);
  f->gr_prim_out_host = app->use_gpu ? mkarr(false, f->num_equations * nb, app->local_ext.volume) :
                                       gkyl_array_acquire(f->gr_prim_out);
  f->calc_gr_fluid_vars = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
    .wv_eqn = f->equation,
    .cbasis = &app->basis,
    .records = f->map_records,
    .mask = app->vm_geom->excision_mask,
    .use_gpu = app->use_gpu,
  });

  // The faces of the edges this rank holds with a flux boundary condition take its flux.
  struct gkyl_dg_gr_euler_auxfields aux_inp = {.prim = f->gr_prim, .records = f->map_records};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .mask = app->vm_geom->excision_mask,
    .excision_bc = f->excision_flux_bc,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * app->cdim; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);

  // Integrated quantities: the components of the state and the energy at infinity.
  int num_integ = gkyl_dg_calc_gr_fluid_vars_num_integrated(f->calc_gr_fluid_vars);
  f->integ_mom = mkarr(app->use_gpu, num_integ, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double) * num_integ);
  }
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, num_integ);
  f->is_first_integ_write_call = true;

  f->prim_vars_func = vm_fluid_species_gr_euler_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_gr_euler_calc_integrated;
  f->write_func = vm_fluid_species_gr_euler_write;
  f->release_func = vm_fluid_species_gr_euler_release;
}

// GR MHD on the spacetime of the app: the speed c_h of the GLM correction of each step, the damping
// of psi, release (the node primitive variables, the integrated quantities and the output are those
// of GR Euler).

// Start of a stage: with an adaptive c_h the first stage of a step sets c_h of the step (the same
// in its three stages) to the largest characteristic speed of the state at its start, in the frame
// of the Eulerian observer (in which c_h is measured).
static void
vm_fluid_species_gr_mhd_stage_start(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, int stage, const struct gkyl_array *fluid
)
{
  if (stage == 1 && f->glm_ch_adaptive) {
    struct timespec tm = gkyl_wall_clock();
    gkyl_dg_calc_gr_fluid_vars_max_speed(f->calc_gr_fluid_vars, &app->local, fluid, f->mhd_speed);
    double ch = vm_fluid_species_mhd_speed_reduce(app, f);
    f->mhd_set_glm_ch_func(f->mhd_eqn, ch);
    gkyl_wv_mhd_set_glm_ch(f->equation, ch);
    app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
  }
}

// Source of the equation object: the damping of psi at the rate alpha c_h/dx_min
// (gkyl_dg_calc_gr_fluid_vars_eqn_source).
static void
vm_fluid_species_gr_mhd_rhs_source(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
  struct gkyl_array *rhs
)
{
  gkyl_dg_calc_gr_fluid_vars_eqn_source(f->calc_gr_fluid_vars, &app->local, fluid, rhs);
}

static void
vm_fluid_species_gr_mhd_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->gr_prim);
  gkyl_array_release(f->gr_prim_out);
  gkyl_array_release(f->gr_prim_out_host);
  gkyl_array_release(f->mhd_speed);
  if (app->use_gpu) {
    gkyl_cu_free(f->red_mhd_speed);
  } else {
    gkyl_free(f->red_mhd_speed);
  }
  gkyl_dg_calc_gr_fluid_vars_release(f->calc_gr_fluid_vars);
  gkyl_dg_eqn_release(f->mhd_eqn);
}

// Initialize the necessary pieces to solve the general relativistic ideal MHD equations with DG on
// the spacetime of the app, with the records of the map of the grid in it (map_records), with the
// GLM correction or no divergence scheme. With glm_ch = 0 in the equation object c_h of each step
// is the largest characteristic speed of the domain at the start of the step, in the frame of the
// Eulerian observer; the damping of psi is a source of the RHS with the rate alpha c_h/dx_min. The
// kernels are those of polynomial order 1.
static void
vm_fluid_species_gr_mhd_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  if (!app->vm_geom->spacetime) {
    gkyl_exit(
      "vm_fluid_species: GR MHD fluid species need the spacetime of the app (spacetime.metric)."
    );
  }
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_species: GR MHD fluid species need polyOrder = 1.");
  }
  enum gkyl_wv_mhd_div_constraint divb = gkyl_wv_mhd_divergence_constraint(f->equation);
  if (divb == GKYL_MHD_DIVB_EIGHT_WAVES) {
    gkyl_exit("vm_fluid_species: GR MHD fluid species take the GLM correction "
              "(GKYL_MHD_DIVB_GLM) or no divergence scheme (GKYL_MHD_DIVB_NONE); the eight-wave "
              "scheme is a finite-volume scheme.");
  }
  // Deferred, not fundamental: the coupling to the GR Maxwell field (a resistive or two-fluid
  // model) has no solver here.
  if (app->has_field || f->info.diffusion.D || f->info.diffusion.Dij) {
    gkyl_exit("vm_fluid_species: GR MHD fluid species take no field and no diffusion.");
  }
  if (f->info.is_static) {
    gkyl_exit("vm_fluid_species: a GR MHD fluid cannot be static (nothing couples to its state).");
  }

  vm_fluid_species_gr_euler_check_walls(app, f);
  vm_fluid_species_gr_euler_check_excision_wall(app, f);

  int nb = app->basis.num_basis;
  f->gr_prim = mkarr(app->use_gpu, 6 * nb, app->local_ext.volume);
  f->calc_gr_fluid_vars = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
    .wv_eqn = f->equation,
    .cbasis = &app->basis,
    .records = f->map_records,
    .mask = app->vm_geom->excision_mask,
    .use_gpu = app->use_gpu,
  });
  int num_prim_out = gkyl_dg_calc_gr_fluid_vars_num_prim_out(f->calc_gr_fluid_vars);
  f->gr_prim_out = mkarr(app->use_gpu, num_prim_out * nb, app->local_ext.volume);
  f->gr_prim_out_host = app->use_gpu ? mkarr(false, num_prim_out * nb, app->local_ext.volume) :
                                       gkyl_array_acquire(f->gr_prim_out);
  f->mhd_speed = mkarr(app->use_gpu, 1, app->local_ext.volume);
  f->red_mhd_speed = app->use_gpu ? gkyl_cu_malloc(sizeof(double)) : gkyl_malloc(sizeof(double));

  // The faces of the edges this rank holds with a flux boundary condition take its flux.
  struct gkyl_dg_gr_mhd_auxfields aux_inp = {.prim = f->gr_prim, .records = f->map_records};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .mask = app->vm_geom->excision_mask,
    .excision_bc = f->excision_flux_bc,
    .use_gpu = app->use_gpu,
  };
  for (int e = 0; e < 2 * app->cdim; ++e) {
    up_inp.bc[e] = f->flux_bc[e];
  }
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&up_inp);
  f->mhd_eqn = gkyl_dg_updater_fluid_acquire_eqn(f->advect_slvr);
  f->mhd_set_glm_ch_func = gkyl_dg_gr_mhd_set_glm_ch;

  bool is_glm = divb == GKYL_MHD_DIVB_GLM;
  f->glm_ch_adaptive = is_glm && gkyl_wv_mhd_glm_ch_is_adaptive(f->equation);
  f->glm_alpha = is_glm ? gkyl_wv_mhd_glm_alpha(f->equation) : 0.0;
  f->glm_dx_min = vm_fluid_species_dx_min(app);
  gkyl_wv_mhd_set_glm_dx_damp(f->equation, f->glm_dx_min);
  if (f->glm_alpha > 0.0) {
    f->rhs_eqn_source_func = vm_fluid_species_gr_mhd_rhs_source;
  }
  f->stage_start_func = vm_fluid_species_gr_mhd_stage_start;

  // Integrated quantities: the components of the state and the energy at infinity.
  int num_integ = gkyl_dg_calc_gr_fluid_vars_num_integrated(f->calc_gr_fluid_vars);
  f->integ_mom = mkarr(app->use_gpu, num_integ, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double) * num_integ);
  }
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, num_integ);
  f->is_first_integ_write_call = true;

  f->prim_vars_func = vm_fluid_species_gr_euler_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_gr_euler_calc_integrated;
  f->write_func = vm_fluid_species_gr_euler_write;
  f->release_func = vm_fluid_species_gr_mhd_release;
}

// Advection function pointers for primitive/auxiliary variables,
// and also write method, release method, and method for calculating integrated quantities.
static void
vm_fluid_species_advect_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  // No primitive variables in advection equation.
}

static void
vm_fluid_species_advect_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  double avals_fluid[1], avals_fluid_global[1];
  // Advection equation integrated quantity: f, f^2
  double advect_int[2];

  // First calculate f
  gkyl_array_clear(f->integ_mom, 0.0);
  gkyl_dg_calc_average_range(&app->basis, 0, f->integ_mom, 0, f->fluid, app->local);
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[1]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, avals_fluid, avals_fluid_global);
  advect_int[0] = avals_fluid_global[0];

  // Now calculate f^2
  gkyl_array_clear(f->integ_mom, 0.0);
  gkyl_dg_calc_l2_range(&app->basis, 0, f->integ_mom, 0, f->fluid, app->local);
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[1]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, avals_fluid, avals_fluid_global);
  advect_int[1] = avals_fluid_global[0];

  gkyl_dynvec_append(f->integ_diag, tm, advect_int);
}

static void
vm_fluid_species_advect_write(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  const char *fmt = "%s-%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, f->name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, f->name, frame);

  // copy data from device to host before writing it out
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, f->fluid);
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm);

  // If frame = 0, as part of initial conditions also write out the applied advection.
  if (frame == 0) {
    const char *fmt_advect = "%s-%s_advect_%d.gkyl";
    int sz_advect = gkyl_calc_strlen(fmt_advect, app->name, f->name, frame);
    char fileNm_advect[sz_advect + 1]; // ensures no buffer overflow
    snprintf(fileNm_advect, sizeof fileNm_advect, fmt_advect, app->name, f->name, frame);

    // copy data from device to host before writing it out
    if (app->use_gpu) {
      gkyl_array_copy(f->app_advect_host, f->app_advect);
    }
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->app_advect_host, fileNm_advect);
  }

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_advect_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->app_advect);
  if (app->use_gpu) {
    gkyl_array_release(f->app_advect_host);
  }
}

// Initialize the necessary pieces to solve an advection equation with DG.
static void
vm_fluid_species_advect_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  // setup FEM representation of applied advection
  //
  f->app_advect = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  f->app_advect_host = f->app_advect;
  if (app->use_gpu) {
    f->app_advect_host = mkarr(false, 3 * app->basis.num_basis, app->local_ext.volume);
  }

  // Evaluate specified advection function at nodes to insure continuity of advection velocity
  struct gkyl_eval_on_nodes *app_advect_proj = gkyl_eval_on_nodes_new(
    &app->grid, &app->basis, 3, f->info.advection.velocity, f->info.advection.velocity_ctx
  );
  gkyl_eval_on_nodes_advance(app_advect_proj, 0.0, &app->local_ext, f->app_advect_host);
  if (app->use_gpu) {
    gkyl_array_copy(f->app_advect, f->app_advect_host);
  }
  gkyl_eval_on_nodes_release(app_advect_proj);

  struct gkyl_dg_advection_auxfields aux_inp = {.u_i = f->app_advect};
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  });

  // array for storing integrated quantities in each cell = f, f^2
  // We compute each separate and then write them to the dynvector f->integ_diag
  f->integ_mom = mkarr(app->use_gpu, 1, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[1]));
  }
  // allocate dynamic-vector to store all-reduced integrated quantities
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 2);
  f->is_first_integ_write_call = true;

  f->positivity_func = vm_fluid_species_no_positivity;
  f->limiter_func = vm_fluid_species_no_limiter;
  f->prim_vars_func = vm_fluid_species_advect_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_advect_calc_integrated;
  f->write_func = vm_fluid_species_advect_write;
  f->release_func = vm_fluid_species_advect_release;
}

// Canonical Poisson Bracket fluid function pointers for primitive/auxiliary variables,
// including computing grad^2 phi = f, where f is (one of) the evolved quantities by
// the canonical Poisson bracket system such as vorticity in incompressible Euler,
// and also write method, release method, and method for calculating integrated quantities.
static void
vm_fluid_species_can_pb_fluid_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  struct timespec wst = gkyl_wall_clock();

  // Gather RHS of Poisson solve into global array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, fluid, f->poisson_rhs_global);

  // Solve the Poisson problem.
  gkyl_fem_poisson_set_rhs(f->fem_poisson, f->poisson_rhs_global, 0);
  gkyl_fem_poisson_solve(f->fem_poisson, f->phi_global);

  // Copy the portion of global potential corresponding to this MPI process to the local potential.
  gkyl_array_copy_range_to_range(f->phi, f->phi_global, &app->local, &f->global_sub_range);

  app->stat.field_rhs_tm += gkyl_time_diff_now_sec(wst);
}

static void
vm_fluid_species_can_pb_fluid_calc_integrated(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  double avals_fluid[1], avals_fluid_global[1];
  // Canonical Poisson bracket for fluid equations integrated quantities: f, f^2, E
  // where E is the integrated energy = integral(phi*f) since f = grad^2 phi -> E = integral(|grad phi|^2)
  double can_pb_int[3];

  // First calculate f
  gkyl_array_clear(f->integ_mom, 0.0);
  gkyl_dg_calc_average_range(&app->basis, 0, f->integ_mom, 0, f->fluid, app->local);
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[1]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, avals_fluid, avals_fluid_global);
  can_pb_int[0] = avals_fluid_global[0];

  // Now calculate f^2
  gkyl_array_clear(f->integ_mom, 0.0);
  gkyl_dg_calc_l2_range(&app->basis, 0, f->integ_mom, 0, f->fluid, app->local);
  gkyl_array_scale_range(f->integ_mom, app->grid.cellVolume, &app->local);
  if (app->use_gpu) {
    gkyl_array_reduce_range(f->red_integ_diag, f->integ_mom, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(avals_fluid, f->red_integ_diag, sizeof(double[1]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(avals_fluid, f->integ_mom, GKYL_SUM, &app->local);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, avals_fluid, avals_fluid_global);
  can_pb_int[1] = avals_fluid_global[0];

  // Now calculate E
  // First solve the Poisson equation for phi
  vm_fluid_species_prim_vars(app, f, f->fluid);
  // integrate |grad phi|^2
  gkyl_array_integrate_advance(
    f->calc_can_pb_energy, f->phi, 1.0, f->can_pb_energy_fac, &app->local, &app->local,
    f->red_can_pb_energy
  );
  gkyl_comm_allreduce(
    app->comm, GKYL_DOUBLE, GKYL_SUM, 1, f->red_can_pb_energy, f->red_can_pb_energy_global
  );
  if (app->use_gpu) {
    gkyl_cu_memcpy(
      avals_fluid_global, f->red_can_pb_energy_global, sizeof(double[1]), GKYL_CU_MEMCPY_D2H
    );
  } else {
    avals_fluid_global[0] = f->red_can_pb_energy_global[0];
  }
  can_pb_int[2] = avals_fluid_global[0];

  gkyl_dynvec_append(f->integ_diag, tm, can_pb_int);
}

static void
vm_fluid_species_can_pb_fluid_write(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame
)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .dt_suggested = app->dt_suggested,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });

  const char *fmt = "%s-%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, f->name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, f->name, frame);

  // copy data from device to host before writing it out
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, f->fluid);
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->fluid_host, fileNm);

  // If fluid species is a canonical PB fluid and we are also solving a
  // Poisson equation, also write out phi, the potential.
  vm_fluid_species_prim_vars(app, f, f->fluid);

  const char *fmt_phi = "%s-phi_%d.gkyl";
  int sz_phi = gkyl_calc_strlen(fmt_phi, app->name, frame);
  char fileNm_phi[sz_phi + 1]; // ensures no buffer overflow
  snprintf(fileNm_phi, sizeof fileNm_phi, fmt_phi, app->name, frame);

  // copy data from device to host before writing it out
  if (app->use_gpu) {
    gkyl_array_copy(f->phi_host, f->phi);
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, f->phi_host, fileNm_phi);

  vlasov_array_meta_release(mt);
}

static void
vm_fluid_species_can_pb_fluid_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  gkyl_array_release(f->phi);
  gkyl_array_release(f->phi_global);
  gkyl_array_release(f->phi_host);
  gkyl_array_release(f->poisson_rhs_global);
  gkyl_array_release(f->can_pb_n0);
  gkyl_array_release(f->epsilon);
  if (f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_MIMA) {
    gkyl_array_release(f->kSq);
  }
  gkyl_fem_poisson_release(f->fem_poisson);

  gkyl_array_release(f->alpha_surf);
  gkyl_array_release(f->sgn_alpha_surf);
  gkyl_array_release(f->const_sgn_alpha);
  gkyl_dg_calc_canonical_pb_fluid_vars_release(f->calc_can_pb_fluid_vars);
  gkyl_array_integrate_release(f->calc_can_pb_energy);
  gkyl_array_release(f->can_pb_energy_fac);
  if (app->use_gpu) {
    gkyl_cu_free(f->red_can_pb_energy);
    gkyl_cu_free(f->red_can_pb_energy_global);
  } else {
    gkyl_free(f->red_can_pb_energy);
    gkyl_free(f->red_can_pb_energy_global);
  }
}

// Initialize the necessary pieces to solve an canonical Poisson bracket fluid system with DG
// such as incompressible Euler, Hasegawa-Mima, and (modified) Hasegawa-Wakatani.
static void
vm_fluid_species_can_pb_fluid_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
)
{
  assert(app->cdim == 2); // Canonical PB fluid only works with cdim = 2.

  // canonical PB fluids couple to a Poisson equation; initialize that
  // here for now, though it might be better to utilize the vp_field
  // infrastructure once that becomes more flexible (JJ: 02/03/2025)
  // Allocate arrays for potential and global rhs of Poisson solve.
  f->phi = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  f->phi_global = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);
  f->poisson_rhs_global =
    mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->global_ext.volume);

  // Host potential for  I/O.
  f->phi_host = app->use_gpu ? mkarr(false, f->phi->ncomp, f->phi->size) :
                               gkyl_array_acquire(f->phi);

  // Initialize background gradient which drives turbulence in some fluid systems such as
  // Hasegawa-Mima and Hasegawa-Wakatani. This background is included as a source via
  // the Poisson bracket: source = {phi, n0} where {., .} is the canonical bracket.
  f->can_pb_n0 = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(f->can_pb_n0, 0.0);
  if (f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_MIMA ||
      f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_WAKATANI) {
    struct gkyl_array *can_pb_n0_host = mkarr(false, app->basis.num_basis, app->local_ext.volume);
    // Evaluate specified background gradient function at nodes to insure continuity of gradient
    struct gkyl_eval_on_nodes *can_pb_n0_proj =
      gkyl_eval_on_nodes_new(&app->grid, &app->basis, 1, f->info.can_pb_n0, f->info.can_pb_n0_ctx);
    gkyl_eval_on_nodes_advance(can_pb_n0_proj, 0.0, &app->local_ext, can_pb_n0_host);
    gkyl_array_copy(f->can_pb_n0, can_pb_n0_host);
    gkyl_eval_on_nodes_release(can_pb_n0_proj);
    gkyl_array_release(can_pb_n0_host);
  }

  // Create global subrange we'll copy the field solver solution from (into local).
  int intersect = gkyl_sub_range_intersect(&f->global_sub_range, &app->global, &app->local);

  // Set the permittivity in the Poisson equation. Just a constant value of -1.0
  // so that overall Poisson equation becomes grad^2 phi = RHS since FEM Poisson
  // solver by default assumes Poisson equation of the form -nabla . (epsilon . grad phi) = RHS.
  f->epsilon = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);
  gkyl_array_clear(f->epsilon, 0.0);
  gkyl_array_shiftc(f->epsilon, -1.0 * pow(sqrt(2.0), app->cdim), 0);

  // Create Poisson solver (periodic boundary conditions only).
  struct gkyl_poisson_bc poisson_bcs = {
    .lo_type = {GKYL_POISSON_PERIODIC, GKYL_POISSON_PERIODIC},
    .up_type = {GKYL_POISSON_PERIODIC, GKYL_POISSON_PERIODIC},
  };
  if (f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_MIMA) {
    // If Hasegawa-Mima, we solve a Helmholtz equations (grad^2 - 1)phi = zeta
    // where zeta is vorticity (the quantity we are evolving).
    f->kSq = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);
    gkyl_array_clear(f->kSq, 0.0);
    gkyl_array_shiftc(f->kSq, pow(sqrt(2.0), app->cdim), 0);
    f->fem_poisson = gkyl_fem_poisson_new(
      &app->global, &app->grid, app->basis, &poisson_bcs, 0, f->epsilon, f->kSq, true, app->use_gpu
    );
  } else {
    f->fem_poisson = gkyl_fem_poisson_new(
      &app->global, &app->grid, app->basis, &poisson_bcs, 0, f->epsilon, NULL, true, app->use_gpu
    );
  }
  f->has_poisson = true;

  // Hasegawa-Wakatani: the adiabatic coupling relaxes phi toward n at the rate
  // alpha (1 + k^2)/k^2, fastest for the longest box mode and independent of the flow, so
  // (like omega_H in gyrokinetics) it enters the time-step limit as a global rate that seeds
  // the CFL rate array; zero for the other canonical PB fluids.
  f->can_pb_alpha_cfl_rate = 0.0;
  if (f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_WAKATANI) {
    double alpha = gkyl_wv_can_pb_hasegawa_wakatani_alpha(f->equation);
    double L_max =
      fmax(app->grid.upper[0] - app->grid.lower[0], app->grid.upper[1] - app->grid.lower[1]);
    double k_min_sq = pow(2.0 * M_PI / L_max, 2);
    f->can_pb_alpha_cfl_rate = alpha * (1.0 + k_min_sq) / k_min_sq;

    // The modified system subtracts the zonal components (1/Ly int dy) of n and phi, which
    // gkyl_dg_calc_canonical_pb_fluid_vars averages over the rank-local y range only, so a
    // decomposition in y would silently subtract partial averages.
    if (gkyl_wv_can_pb_hasegawa_wakatani_is_modified(f->equation)) {
      for (int r = 0; r < app->decomp->ndecomp; ++r) {
        if (gkyl_range_shape(&app->decomp->ranges[r], 1) != gkyl_range_shape(&app->global, 1)) {
          gkyl_exit(
            "vm_fluid_species: the modified Hasegawa-Wakatani system does not support a decomposition in y."
          );
        }
      }
    }
  }

  // Need to figure out size of alpha_surf and sgn_alpha_surf by finding size of surface basis set
  struct gkyl_basis surf_basis, surf_quad_basis;
  if (app->basis.b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&surf_basis, app->cdim - 1, app->poly_order);
  } else if (app->basis.b_type == GKYL_BASIS_MODAL_TENSOR) {
    gkyl_cart_modal_tensor(&surf_basis, app->cdim - 1, app->poly_order);
  } else {
    assert(false);
  }
  gkyl_cart_modal_tensor(&surf_quad_basis, app->cdim - 1, app->poly_order);
  int alpha_surf_sz = app->cdim * surf_basis.num_basis;
  int sgn_alpha_surf_sz =
    app->cdim * surf_quad_basis.num_basis; // sign(alpha) is store at quadrature points

  // allocate arrays to store fields:
  // 1. alpha_surf (surface configuration space velocity)
  // 2. sgn_alpha_surf (sign(alpha_surf) at quadrature points)
  // 3. const_sgn_alpha (boolean for if sign(alpha_surf) is a constant, either +1 or -1)
  f->alpha_surf = mkarr(app->use_gpu, alpha_surf_sz, app->local_ext.volume);
  f->sgn_alpha_surf = mkarr(app->use_gpu, sgn_alpha_surf_sz, app->local_ext.volume);
  f->const_sgn_alpha = mk_int_arr(app->use_gpu, app->cdim, app->local_ext.volume);

  // Initialize alpha_surf calculator and source functions for different canonical PB fluids.
  // NOTE: If solving the modified Hasegawa-Wakatani system which subtracts the zonal components
  // of n and phi, the simulation *must not* have any decomposition in y (checked above).
  f->calc_can_pb_fluid_vars = gkyl_dg_calc_canonical_pb_fluid_vars_new(
    &app->grid, &app->basis, &app->local, &app->local_ext, f->equation, app->use_gpu
  );

  struct gkyl_dg_canonical_pb_fluid_auxfields aux_inp = {
    .phi = f->phi,
    .alpha_surf = f->alpha_surf,
    .sgn_alpha_surf = f->sgn_alpha_surf,
    .const_sgn_alpha = f->const_sgn_alpha,
  };
  f->advect_slvr = gkyl_dg_updater_fluid_inew(&(struct gkyl_dg_updater_fluid_inp){
    .grid = &app->grid,
    .cbasis = &app->basis,
    .conf_range = &app->local,
    .wv_eqn = f->equation,
    .aux_inp = &aux_inp,
    .conf_flux_surf = f->conf_flux_surf,
    .use_gpu = app->use_gpu,
  });

  // Canonical Poisson bracket for fluid equations integrated quantities: f, f^2, E
  // where E is the integrated energy = integral(phi*f) since f = grad^2 phi -> E = integral(|grad phi|^2)
  // We compute each separate and then write them to the dynvector f->integ_diag
  f->integ_mom = mkarr(app->use_gpu, 1, app->local_ext.volume);
  if (app->use_gpu) {
    f->red_integ_diag = gkyl_cu_malloc(sizeof(double[1]));
    f->red_can_pb_energy = gkyl_cu_malloc(sizeof(double[1]));
    f->red_can_pb_energy_global = gkyl_cu_malloc(sizeof(double[1]));
  } else {
    f->red_can_pb_energy = gkyl_malloc(sizeof(double[1]));
    f->red_can_pb_energy_global = gkyl_malloc(sizeof(double[1]));
  }
  // allocate dynamic-vector to store all-reduced integrated quantities
  f->integ_diag = gkyl_dynvec_new(GKYL_DOUBLE, 3);
  f->is_first_integ_write_call = true;

  // Specialized updater for integrating |grad phi|^2
  f->can_pb_energy_fac = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkyl_array_shiftc(
    f->can_pb_energy_fac, pow(sqrt(2.0), app->cdim), 0
  ); // Sets can_pb_energy_fac = 1.
  f->calc_can_pb_energy = gkyl_array_integrate_new(
    &app->grid, &app->basis, 1, GKYL_ARRAY_INTEGRATE_OP_GRAD_SQ, app->use_gpu
  );

  f->positivity_func = vm_fluid_species_no_positivity;
  f->limiter_func = vm_fluid_species_no_limiter;
  f->prim_vars_func = vm_fluid_species_can_pb_fluid_prim_vars;
  f->calc_integrated_mom_func = vm_fluid_species_can_pb_fluid_calc_integrated;
  f->write_func = vm_fluid_species_can_pb_fluid_write;
  f->release_func = vm_fluid_species_can_pb_fluid_release;
}

// Volume element sqrt(gamma) of a chart of flat space at the coordinates xn (those of the context).
static double
vm_fluid_species_chart_sqrt_det(const struct gkyl_chart_metric_ctx *chart_ctx, const double *xn)
{
  struct gkyl_gr_metric_point mp;
  gkyl_chart_eval_metric_point(0.0, xn, (double *)&mp, (void *)chart_ctx);
  const double(*g)[3] = mp.metric;
  double det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
               g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
               g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
  return sqrt(det);
}

void
vm_fluid_species_proj_conf_func(
  gkyl_vlasov_app *app, const struct vm_fluid_species *f, evalf_t func, void *ctx, int num_ret_vals,
  double tm, struct gkyl_array *out
)
{
  if (f->is_mapped) {
    struct gkyl_array *func_jac =
      mkarr(false, num_ret_vals * app->basis.num_basis, app->local_ext.volume);
    gkyl_dg_geom_proj_jac(
      f->dg_geom, &app->basis, &app->local_ext, tm, func, ctx, num_ret_vals, func_jac
    );
    gkyl_dg_geom_divide_jac(f->dg_geom, &app->basis, &app->local_ext, num_ret_vals, func_jac, out);
    gkyl_array_release(func_jac);
  } else {
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->basis.poly_order + 1,
      .num_ret_vals = num_ret_vals,
      .eval = func,
      .ctx = ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
    gkyl_proj_on_basis_advance(proj, tm, &app->local_ext, out);
    gkyl_proj_on_basis_release(proj);
  }
}

struct gkyl_array *
vm_fluid_species_profile_new(
  gkyl_vlasov_app *app, const struct vm_fluid_species *f, evalf_t func, void *ctx, double scale
)
{
  if (!f->is_mapped) {
    return vm_pkpm_species_coll_profile_new(app, func, ctx, scale);
  }
  struct gkyl_array *modal_ho = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  vm_fluid_species_proj_conf_func(app, f, func, ctx, 1, 0.0, modal_ho);
  gkyl_array_scale(modal_ho, scale);
  struct gkyl_array *nodal_ho = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  gkyl_dg_conf_nodal_conf_to_nodal(app->conf_nodal, &app->local_ext, modal_ho, nodal_ho);
  gkyl_array_release(modal_ho);
  struct gkyl_array *nodal = nodal_ho;
  if (app->use_gpu) {
    nodal = mkarr(true, nodal_ho->ncomp, nodal_ho->size);
    gkyl_array_copy(nodal, nodal_ho);
    gkyl_array_release(nodal_ho);
  }
  return nodal;
}

void
vm_fluid_species_project_state(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, evalf_t func, void *ctx, double t0
)
{
  if (fluid_species->is_chart) {
    // In a chart of flat space: the function gives the state times the volume element of the
    // chart, in the basis of the chart, at the coordinates of the nodes of the geometry; it is
    // projected with the Jacobian of the map.
    gkyl_dg_geom_proj_jac(
      fluid_species->dg_geom, &app->basis, &app->local_ext, t0, func, ctx,
      fluid_species->num_equations, fluid_species->fluid_host
    );
  } else if (fluid_species->is_mapped) {
    // On the mapping mapc2p: the function at the positions of the nodes of the geometry, in the
    // Cartesian components of the physical space (a general relativistic fluid: the state times
    // sqrt(gamma) with the covariant momentum in the basis of the chart of the spacetime),
    // projected with the Jacobian of the map (extended range: the ghost cells have the geometry of
    // the map beyond the domain).
    gkyl_dg_geom_proj_jac(
      fluid_species->dg_geom, &app->basis, &app->local_ext, t0, func, ctx,
      fluid_species->num_equations, fluid_species->fluid_host
    );
  } else if (fluid_species->info.eval_on_nodes) {
    // Sampled at the physical coordinates of the position map.
    struct gkyl_eval_on_nodes *ev = gkyl_eval_on_nodes_inew(&(struct gkyl_eval_on_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .num_ret_vals = fluid_species->num_equations,
      .eval = func,
      .ctx = ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
    gkyl_eval_on_nodes_advance(ev, t0, &app->local_ext, fluid_species->fluid_host);
    gkyl_eval_on_nodes_release(ev);
  } else {
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->poly_order + 1,
      .num_ret_vals = fluid_species->num_equations,
      .eval = func,
      .ctx = ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
    gkyl_proj_on_basis_advance(proj, t0, &app->local_ext, fluid_species->fluid_host);
    gkyl_proj_on_basis_release(proj);
  }
  if (app->use_gpu) {
    gkyl_array_copy(fluid_species->fluid, fluid_species->fluid_host);
  }
  // The evolved state carries the position-map Jacobian (identity map: unchanged).
  fluid_species->weight_func(app, fluid_species->fluid, &app->local_ext);
}

// Methods common to all fluid equation types, assigned in
// vm_fluid_species_init.
static void
vm_fluid_species_apply_ic_enabled(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double t0
)
{
  vm_fluid_species_project_state(
    app, fluid_species, fluid_species->info.init, fluid_species->info.ctx, t0
  );
  // Excised cells start empty, but for those of the rim with a fixed-function boundary condition
  // on the surface of the excised cells, which hold the initial condition as the ghost cells of
  // such an edge do; no updater changes them.
  if (app->vm_geom->excision_live) {
    vm_excision_empty(
      app, app->vm_geom, fluid_species->excision_bc == GKYL_SPECIES_FIXED_FUNC, fluid_species->fluid
    );
  }

  // The held state of the inflow BCs is the initial condition (ghost cells included).
  if (fluid_species->bc_inflow_fixed) {
    gkyl_array_copy(fluid_species->bc_inflow_fixed, fluid_species->fluid);
  }

  // Copy the initial conditions of the ghost cells (the continuation of the initial condition,
  // as the fixed-function boundary of the field holds) into the buffers of fixed-function BCs,
  // before the limiter below applies the BCs.
  for (int d = 0; d < app->cdim; ++d) {
    if (fluid_species->lower_bc[d] == GKYL_SPECIES_FIXED_FUNC) {
      gkyl_array_copy_to_buffer(
        fluid_species->bc_buffer_lo_fixed[d]->data, fluid_species->fluid, &app->lower_ghost[d]
      );
    }
    if (fluid_species->upper_bc[d] == GKYL_SPECIES_FIXED_FUNC) {
      gkyl_array_copy_to_buffer(
        fluid_species->bc_buffer_up_fixed[d]->data, fluid_species->fluid, &app->upper_ghost[d]
      );
    }
  }

  // Apply limiter at t=0 to insure slopes are well-behaved at beginning of simulation. It sees the
  // ghost cells of the boundary conditions, as the limiter of every stage does (the projection
  // fills them with the continuation of the initial condition), so the initial state is one the
  // stages keep.
  vm_fluid_species_apply_bc(app, fluid_species, fluid_species->fluid);
  vm_fluid_species_limiter(app, fluid_species, fluid_species->fluid);

  // Pre-compute applied acceleration in case it's time-independent
  vm_fluid_species_calc_app_accel(app, fluid_species, t0);
}
// Forces in the RHS of the fluid species, assigned in vm_fluid_species_init.
// None: no force, or the implicit fluid-EM coupling applies them.
static void
vm_fluid_species_rhs_force_none(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
}

// Applied acceleration (external forces) of a fluid without a field.
static void
vm_fluid_species_rhs_force_app_accel(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  gkyl_dg_calc_fluid_vars_source(
    fluid_species->calc_fluid_vars, &app->local, fluid_species->app_accel, fluid, rhs
  );
}

// Applied acceleration and Lorentz force of a fluid coupled explicitly to the Maxwell field:
// qmem = [app_accel + q/m (E + E_ext), q/m (B + B_ext)], as for a kinetic species.
static void
vm_fluid_species_rhs_force_em(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  double qbym = fluid_species->charge / fluid_species->mass;
  // the physical field (a field on a position map or on the mapping mapc2p carries the Jacobian)
  if (fluid_species->em_no_J) {
    vm_field_physical(app, app->field, &app->local, em, fluid_species->em_no_J);
    em = fluid_species->em_no_J;
  }
  gkyl_array_set_offset(fluid_species->qmem, qbym, em, 0);
  gkyl_array_accumulate_range(fluid_species->qmem, qbym, app->field->ext_em, &app->local);
  gkyl_array_accumulate_range(fluid_species->qmem, 1.0, fluid_species->app_accel, &app->local);
  gkyl_dg_calc_fluid_vars_em_source(
    fluid_species->calc_fluid_vars, &app->local, fluid_species->qmem, app->src_omega_p_sq, fluid,
    fluid_species->cflrate, rhs
  );
}

// Applied acceleration of a special relativistic Euler fluid without a field (a force per unit
// rest mass, D a in the momentum and D v . a in tau), with the node velocities of the stage.
static void
vm_fluid_species_rhs_force_app_accel_sr(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  gkyl_dg_calc_sr_fluid_vars_accel_source(
    fluid_species->calc_sr_fluid_vars, &app->local, fluid_species->app_accel, fluid,
    fluid_species->sr_prim, fluid_species->cflrate, rhs
  );
}

// Applied acceleration and Lorentz force of a special relativistic Euler fluid coupled explicitly
// to the Maxwell field: qmem = [app_accel + q/m (E + E_ext), q/m (B + B_ext)], as for a kinetic
// species, with the node velocities of the stage.
static void
vm_fluid_species_rhs_force_em_sr(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  double qbym = fluid_species->charge / fluid_species->mass;
  // the physical field (a field on a position map or on the mapping mapc2p carries the Jacobian)
  if (fluid_species->em_no_J) {
    vm_field_physical(app, app->field, &app->local, em, fluid_species->em_no_J);
    em = fluid_species->em_no_J;
  }
  gkyl_array_set_offset(fluid_species->qmem, qbym, em, 0);
  gkyl_array_accumulate_range(fluid_species->qmem, qbym, app->field->ext_em, &app->local);
  gkyl_array_accumulate_range(fluid_species->qmem, 1.0, fluid_species->app_accel, &app->local);
  gkyl_dg_calc_sr_fluid_vars_em_source(
    fluid_species->calc_sr_fluid_vars, &app->local, fluid_species->qmem, app->src_omega_p_sq, fluid,
    fluid_species->sr_prim, fluid_species->cflrate, rhs
  );
}

// Compute the RHS for fluid species update, returning maximum stable
// time-step.
static double
vm_fluid_species_rhs_enabled(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  struct timespec wst = gkyl_wall_clock();

  double omegaCfl = 1 / DBL_MAX;

  // The CFL rate starts from the adiabatic-coupling rate of Hasegawa-Wakatani (zero for the other
  // fluids); the advection and diffusion updaters accumulate their rates on top of it.
  gkyl_array_clear(fluid_species->cflrate, fluid_species->can_pb_alpha_cfl_rate);
  gkyl_array_clear(rhs, 0.0);

  // If we are solving a Poisson equation, need to compute
  // surface characteristics from potential and source update.
  if (fluid_species->has_poisson) {
    struct timespec tm = gkyl_wall_clock();

    // Compute the surface characteristics from the potential.
    gkyl_dg_calc_canonical_pb_fluid_vars_alpha_surf(
      fluid_species->calc_can_pb_fluid_vars, &app->local, &app->local_ext, fluid_species->phi,
      fluid_species->alpha_surf, fluid_species->sgn_alpha_surf, fluid_species->const_sgn_alpha
    );

    // Increment the source contribution for certain canonical PB fluids onto the RHS.
    gkyl_canonical_pb_fluid_vars_source(
      fluid_species->calc_can_pb_fluid_vars, &app->local, fluid_species->phi,
      fluid_species->can_pb_n0, fluid, rhs
    );

    app->stat.fluid_species_vars_tm += gkyl_time_diff_now_sec(tm);
  }

  gkyl_dg_updater_fluid_advance(
    fluid_species->advect_slvr, &app->local, fluid, fluid_species->cflrate, rhs
  );

  // Accumulate the forces the fluid applies itself: external forces without a
  // field, and the Lorentz force of a field coupled explicitly. With the implicit
  // fluid-EM coupling the source solve applies them, see vm_fluid_em_coupling.c.
  fluid_species->rhs_force_func(app, fluid_species, fluid, em, rhs);

  // Source of the equation (the damping of psi of MHD).
  fluid_species->rhs_eqn_source_func(app, fluid_species, fluid, rhs);

  // Collisions with static species, with explicit sources (Euler and isothermal Euler: the
  // right-hand side is that of the evolved state).
  vm_coll_static_rhs(app, fluid_species->species, fluid, app->pos_map->jacob_pos_gauss, rhs);

  // Explicit temperature source (Euler).
  vm_fluid_species_temp_source_rhs(app, fluid_species, fluid, rhs);

  // Particle loss rate through the absorbing walls, for boundary-flux sources.
  if (fluid_species->has_wall_flux) {
    vm_fluid_species_calc_wall_loss(app, fluid_species);
  }

  if (fluid_species->has_diffusion) {
    if (fluid_species->info.diffusion.Dij) {
      gkyl_dg_updater_diffusion_gen_advance(
        fluid_species->diff_slvr_gen, &app->local, fluid_species->diffD, fluid,
        fluid_species->cflrate, rhs
      );
    } else if (fluid_species->info.diffusion.D) {
      gkyl_dg_updater_diffusion_fluid_advance(
        fluid_species->diff_slvr, &app->local, fluid_species->diffD, fluid, fluid_species->cflrate,
        rhs
      );
    }
  }

  // the share of the transport force the source step took (vm_fluid_em_coupling_coll_transport)
  if (fluid_species->coll_share_rhs) {
    gkyl_array_accumulate_range(rhs, 1.0, fluid_species->coll_share_rhs, &app->local);
  }

  gkyl_array_reduce_range(
    fluid_species->omegaCfl_ptr, fluid_species->cflrate, GKYL_MAX, &app->local
  );

  double omegaCfl_ho[1];
  if (app->use_gpu) {
    gkyl_cu_memcpy(omegaCfl_ho, fluid_species->omegaCfl_ptr, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    omegaCfl_ho[0] = fluid_species->omegaCfl_ptr[0];
  }
  omegaCfl = omegaCfl_ho[0];

  app->stat.fluid_species_rhs_tm += gkyl_time_diff_now_sec(wst);

  return app->cfl / omegaCfl;
}
// Forward-Euler accumulate for the fluid state (out = dt*out + inp).
static void
vm_fluid_species_step_f_enabled(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  gkyl_array_accumulate(gkyl_array_scale(out, dt), 1.0, inp);
}
// Combine fluid RK stages (out = c1*arr1 + c2*arr2 over rng).
static void
vm_fluid_species_combine_enabled(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  gkyl_array_accumulate_range(gkyl_array_set_range(out, c1, arr1, rng), c2, arr2, rng);
}
// Copy the fluid state (out = inp over range).
static void
vm_fluid_species_copy_range_enabled(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  gkyl_array_copy_range(out, inp, range);
}

// Determine which directions are periodic and which directions are not periodic,
// and then apply boundary conditions for fluid species
static void
vm_fluid_species_apply_bc_enabled(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species, struct gkyl_array *f
)
{
  struct timespec wst = gkyl_wall_clock();

  int num_periodic_dir = app->num_periodic_dir, cdim = app->cdim;
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, num_periodic_dir, app->periodic_dirs, f
  );
  // The ghost cells of the wedge directions take the periodic image too, whose momentum is
  // rotated below.
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, fluid_species->num_wedge_dirs,
    fluid_species->wedge_dirs, f
  );

  int is_np_bc[3] = {1, 1, 1}; // flags to indicate if direction is not periodic
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np_bc[app->periodic_dirs[d]] = 0;
  }

  for (int d = 0; d < cdim; ++d) {
    if (is_np_bc[d]) {
      switch (fluid_species->lower_bc[d]) {
        case GKYL_SPECIES_COPY:
        case GKYL_SPECIES_ABSORB:
        case GKYL_SPECIES_REFLECT:
        case GKYL_SPECIES_NO_SLIP:
        case GKYL_SPECIES_AXIS:
          gkyl_bc_basic_advance(fluid_species->bc_lo[d], fluid_species->bc_buffer, f);
          break;
        case GKYL_SPECIES_FIXED_FUNC:
          gkyl_bc_basic_advance(fluid_species->bc_lo[d], fluid_species->bc_buffer_lo_fixed[d], f);
          break;
        case GKYL_SPECIES_INFLOW:
          gkyl_dg_calc_sr_fluid_vars_bc_inflow(
            fluid_species->calc_sr_fluid_vars, d, GKYL_LOWER_EDGE, &app->lower_ghost[d],
            fluid_species->bc_inflow_fixed, f
          );
          break;
        case GKYL_SPECIES_OPEN:
          gkyl_dg_calc_sr_fluid_vars_bc_open(
            fluid_species->calc_sr_fluid_vars, d, GKYL_LOWER_EDGE, &app->lower_ghost[d],
            fluid_species->bc_inflow_fixed, f
          );
          break;
        case GKYL_SPECIES_WEDGE:
          if (fluid_species->wedge_lo[d]) {
            gkyl_dg_bc_wedge_advance(fluid_species->wedge_lo[d], f);
          }
          break;
        default:
          break;
      }

      switch (fluid_species->upper_bc[d]) {
        case GKYL_SPECIES_COPY:
        case GKYL_SPECIES_ABSORB:
        case GKYL_SPECIES_REFLECT:
        case GKYL_SPECIES_NO_SLIP:
        case GKYL_SPECIES_AXIS:
          gkyl_bc_basic_advance(fluid_species->bc_up[d], fluid_species->bc_buffer, f);
          break;
        case GKYL_SPECIES_FIXED_FUNC:
          gkyl_bc_basic_advance(fluid_species->bc_up[d], fluid_species->bc_buffer_up_fixed[d], f);
          break;
        case GKYL_SPECIES_INFLOW:
          gkyl_dg_calc_sr_fluid_vars_bc_inflow(
            fluid_species->calc_sr_fluid_vars, d, GKYL_UPPER_EDGE, &app->upper_ghost[d],
            fluid_species->bc_inflow_fixed, f
          );
          break;
        case GKYL_SPECIES_OPEN:
          gkyl_dg_calc_sr_fluid_vars_bc_open(
            fluid_species->calc_sr_fluid_vars, d, GKYL_UPPER_EDGE, &app->upper_ghost[d],
            fluid_species->bc_inflow_fixed, f
          );
          break;
        case GKYL_SPECIES_WEDGE:
          if (fluid_species->wedge_up[d]) {
            gkyl_dg_bc_wedge_advance(fluid_species->wedge_up[d], f);
          }
          break;
        default:
          break;
      }
    }
  }

  gkyl_comm_array_sync(app->comm, &app->local, &app->local_ext, f);

  app->stat.fluid_species_bc_tm += gkyl_time_diff_now_sec(wst);
}

// Read the fluid state from a file and rebuild what a restart does not carry:
// the source and the applied acceleration. The BCs are rebuilt separately
// (vlasov_species_restart_bc), after every species is read.
static struct gkyl_app_restart_status
vm_fluid_species_from_file_enabled(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const char *fname
)
{
  struct gkyl_app_restart_status rstat = vlasov_header_from_file(app, fname);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    if (fluid_species->is_mapped) {
      // The evolved state of the frame, from the restart file written with it.
      cstr fileNm_restart =
        cstr_from_fmt("%s-%s_restart_%d.gkyl", app->name, fluid_species->name, rstat.frame);
      rstat.io_status = gkyl_comm_array_read(
        app->comm, &app->grid, &app->local, fluid_species->fluid_host, fileNm_restart.str
      );
      cstr_drop(&fileNm_restart);
    } else {
      rstat.io_status =
        gkyl_comm_array_read(app->comm, &app->grid, &app->local, fluid_species->fluid_host, fname);
    }
    if (app->use_gpu) {
      gkyl_array_copy(fluid_species->fluid, fluid_species->fluid_host);
    }
    // The file holds the physical state; the evolved one carries the position-map Jacobian.
    fluid_species->weight_func(app, fluid_species->fluid, &app->local);
  }
  // A non-evolving applied acceleration likewise keeps its value at 0.0.
  vm_fluid_species_calc_app_accel(
    app, fluid_species, fluid_species->app_accel_evolve ? rstat.stime : 0.0
  );

  return rstat;
}

// Source of the fluid species onto its RHS.
static void
vm_fluid_species_rhs_source_enabled(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *rhs
)
{
  vm_fluid_species_source_rhs(app, fluid_species, &fluid_species->src, rhs);
}

static void
vm_fluid_species_rhs_source_disabled(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *rhs
)
{
}

// Write the integrated fluid quantities gathered since the last write.
static void
vm_fluid_species_write_integrated_mom_enabled(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (rank == 0) {
    // write out integrated diagnostic moments
    const char *fmt = "%s-%s-%s.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->name, f->name, "imom");
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(fileNm, sizeof fileNm, fmt, app->name, f->name, "imom");

    if (f->is_first_integ_write_call) {
      gkyl_dynvec_write(f->integ_diag, fileNm);
      f->is_first_integ_write_call = false;
    } else {
      gkyl_dynvec_awrite(f->integ_diag, fileNm);
    }
  }
  gkyl_dynvec_clear(f->integ_diag);
}

// Methods of a static fluid species, assigned in vm_fluid_species_init: its state is the
// projection of its initial condition and nothing changes it.
static void
vm_fluid_species_apply_ic_static(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double t0
)
{
  vm_fluid_species_project_state(
    app, fluid_species, fluid_species->info.init, fluid_species->info.ctx, t0
  );
}

static double
vm_fluid_species_rhs_static(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  double dt_out = DBL_MAX;
  return dt_out;
}

static void
vm_fluid_species_step_f_static(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  // do nothing
}

static void
vm_fluid_species_combine_static(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  // do nothing
}

static void
vm_fluid_species_copy_range_static(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  // do nothing
}

static void
vm_fluid_species_apply_bc_static(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species, struct gkyl_array *f
)
{
  // do nothing
}

static void
vm_fluid_species_calc_integrated_mom_static(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm
)
{
  // do nothing
}

static void
vm_fluid_species_write_static(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame)
{
  // The state does not change: it is in the file of frame 0.
}

static void
vm_fluid_species_write_integrated_mom_static(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  // do nothing
}

// Set the methods of a static fluid species, over those of its equation and of an evolving one.
// It has the state alone: the right-hand side, the limiters, the boundary conditions and the
// integrated diagnostics are empty, and nothing may add to it.
static void
vm_fluid_species_init_static(struct gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  if (f->source_id || f->tsrc.is_on) {
    gkyl_exit("vm_fluid_species: a static species cannot have a source.");
  }
  if (f->bg.is_held) {
    gkyl_exit("vm_fluid_species: a held background needs an evolving species.");
  }
  if (f->has_wall_flux) {
    // The wall losses are formed from the face fluxes of the solver, which a static species never
    // runs.
    gkyl_exit(
      "vm_fluid_species: a static species cannot have absorbing walls (deferred: its fixed wall losses are not computed)."
    );
  }
  f->apply_ic_func = vm_fluid_species_apply_ic_static;
  f->rhs_func = vm_fluid_species_rhs_static;
  f->step_f_func = vm_fluid_species_step_f_static;
  f->combine_func = vm_fluid_species_combine_static;
  f->copy_func = vm_fluid_species_copy_range_static;
  f->bc_func = vm_fluid_species_apply_bc_static;
  f->limiter_func = vm_fluid_species_no_limiter;
  f->positivity_func = vm_fluid_species_no_positivity;
  f->calc_integrated_mom_func = vm_fluid_species_calc_integrated_mom_static;
  f->write_frame_func = vm_fluid_species_write_static;
  f->write_integrated_mom_func = vm_fluid_species_write_integrated_mom_static;
}

// Limiters of an Euler-family fluid, with the geometry of the grid of the records: the positivity
// limiter, and the characteristic slope limiter (limit_fluid), which compares the constant physical
// states that have the cell averages of the evolved state.
// The slope limiter reads ghost cell averages at the edges of the global domain this rank holds
// whose ghost cells hold a copy or a mirror image of the boundary cells. They are extrapolated
// linearly from the two cells next to the edge, so the limiter of the boundary cell compares its
// slope with the one-sided difference of averages instead of zero (copy, absorbing) or a mirrored
// difference (walls); at a reflecting wall the normal momentum, at a no-slip wall every momentum
// component, is mirrored (odd). In Cartesian coordinates the momentum is mirrored along the normal
// of each face of a reflecting wall (the wave geometry of the grid). In a chart of flat space a
// reflecting wall, and in every chart an axis, mirror the momentum component along the leg of their
// direction of the frames of the nodes (gkyl_dg_fluid_limiter). The edge is then a coordinate
// surface of the chart (checked in vm_fluid_species_init). A reflecting wall of a general
// relativistic fluid is at rest in the coordinates: with a shift through it a gas at rest has a
// normal momentum there, and every component is extrapolated.
// Periodic edges, the edges between ranks and fixed-function, inflow and open edges (whose ghost
// cells hold the exterior state) keep their ghost cells.
static void
vm_fluid_species_limiter_init(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, const int *is_np
)
{
  assert(f->num_equations <= 10);
  bool is_gr_fluid = vm_fluid_species_is_gr(f->eqn_type);
  bool is_mhd = f->eqn_type == GKYL_EQN_MHD || f->eqn_type == GKYL_EQN_SR_MHD;
  bool is_ten_moment = f->eqn_type == GKYL_EQN_TEN_MOMENT;
  struct gkyl_dg_fluid_limiter_inp limiter_inp = {
    .wv_eqn = f->equation,
    .cbasis = &app->basis,
    .range = &app->local_ext,
    .records = f->map_records,
    .positivity_eps = f->info.positivity_eps,
    .limiter_fac = f->info.limiter_fac,
    .mask = is_gr_fluid ? app->vm_geom->excision_mask : 0,
    .excision_bc = f->excision_flux_bc,
    .use_gpu = app->use_gpu,
  };
  // The edges this rank holds on an axis of the chart.
  for (int e = 0; e < 2 * app->cdim; ++e) {
    limiter_inp.axis[e] = f->flux_bc[e] == GKYL_DG_FLUID_FLUX_BC_AXIS;
  }
  f->limiter = gkyl_dg_fluid_limiter_inew(&limiter_inp);
  f->positivity_func = vm_fluid_species_euler_positivity;
  f->limiter_func = vm_fluid_species_euler_limiter;
  if (!f->info.limit_fluid) {
    return;
  }

  // Ghost rules of the slope limiter.
  for (int d = 0; d < app->cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      bool is_lower = e == 0;
      bool holds_edge = is_lower ? app->local.lower[d] == app->global.lower[d] :
                                   app->local.upper[d] == app->global.upper[d];
      enum gkyl_species_bc_type bc = is_lower ? f->lower_bc[d] : f->upper_bc[d];
      // components of an Euler-family, MHD or ten-moment state (at most 10)
      bool is_odd[10] = {false};
      bool fill = true, is_cart_wall = false;
      switch (bc) {
        case GKYL_SPECIES_COPY:
        case GKYL_SPECIES_ABSORB:
          break;
        case GKYL_SPECIES_REFLECT:
          // MHD (Cartesian and position-map grids): the normal momentum and the normal field are
          // odd, as the wall of the wave geometry gives on these grids for one vector.
          // Ten-moment: the normal momentum and the components P_nt of the second moment are odd.
          is_cart_wall = !f->is_chart && !is_gr_fluid && !is_mhd && !is_ten_moment;
          is_odd[1 + d] = f->is_chart || is_mhd || is_ten_moment;
          is_odd[5 + d] = is_mhd;
          for (int k = 0; k < 6 && is_ten_moment; ++k) {
            const int ax[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
            is_odd[4 + k] = (ax[k][0] == d) != (ax[k][1] == d);
          }
          break;
        case GKYL_SPECIES_AXIS:
          // The momentum and (GR MHD) field components along the leg of the direction.
          is_odd[1 + d] = true;
          is_odd[5 + d] = f->eqn_type == GKYL_EQN_GR_MHD;
          break;
        case GKYL_SPECIES_NO_SLIP:
          is_odd[1] = is_odd[2] = is_odd[3] = true;
          is_odd[5 + d] = is_mhd;
          break;
        default:
          fill = false;
          break;
      }
      if (is_np[d] && holds_edge && fill) {
        struct gkyl_dg_limiter_ghost_inp inp = {
          .dir = d,
          .edge = is_lower ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE,
          .num_comp = f->num_equations,
          .num_basis = app->basis.num_basis,
          .is_odd = is_odd,
          .wall_geom = is_cart_wall ? app->geom : 0,
          .wall_vec_comp = 1,
          .range = &app->local,
          .range_ext = &app->local_ext,
          .ghost_r = is_lower ? &app->lower_ghost[d] : &app->upper_ghost[d],
          .use_gpu = app->use_gpu,
        };
        f->lim_ghost[f->num_lim_ghost++] = gkyl_dg_limiter_ghost_inew(&inp);
      }
    }
  }
}

// The physical state of a state on the identity map: the state itself.
static const struct gkyl_array *
vm_fluid_species_physical_identity(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  return fluid;
}

// The physical state on a position map: the state divided by J (constant in a cell), over the
// extended range (the ghost cells carry the J of their boundary cell or of their neighbor).
static const struct gkyl_array *
vm_fluid_species_physical_mapped(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  gkyl_vlasov_position_map_divide_jacobpos_conf(
    app->pos_map, &app->local_ext, fluid->ncomp, fluid, f->fluid_no_J
  );
  return f->fluid_no_J;
}

static void
vm_fluid_species_weight_identity(
  gkyl_vlasov_app *app, struct gkyl_array *arr, const struct gkyl_range *range
)
{
}

static void
vm_fluid_species_weight_mapped(
  gkyl_vlasov_app *app, struct gkyl_array *arr, const struct gkyl_range *range
)
{
  gkyl_vlasov_position_map_rescale_jacobpos_conf(app->pos_map, range, arr, arr);
}

// The physical state of a state on the mapping mapc2p, for the output: the state times the
// reciprocal of the projection of the Jacobian of the map at the nodes of the geometry, over the
// local range (on the host).
static const struct gkyl_array *
vm_fluid_species_physical_mapc2p(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  const struct gkyl_array *fluid_ho = fluid;
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_host, fluid);
    fluid_ho = f->fluid_host;
  }
  gkyl_dg_geom_divide_jac(
    f->dg_geom, &app->basis, &app->local, f->num_equations, fluid_ho, f->fluid_no_J_host
  );
  if (app->use_gpu) {
    gkyl_array_copy(f->fluid_no_J, f->fluid_no_J_host);
  }
  return f->fluid_no_J;
}

// The physical state of a state in a chart of flat space, for the output: the state times the
// reciprocal of the projection of J sqrt(gamma) at the nodes of the solve, over the local range.
static const struct gkyl_array *
vm_fluid_species_physical_chart(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
)
{
  gkyl_dg_calc_fluid_vars_physical(f->calc_fluid_vars, &app->local, fluid, f->fluid_no_J);
  return f->fluid_no_J;
}

// Whether the metric of the chart repeats over the extent of direction dir, at the cell centers
// of the local range (with mapc2p, at the coordinates of the chart the map gives).
static bool
vm_fluid_species_chart_is_periodic(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx, int dir
)
{
  int cdim = app->cdim;
  double len = app->grid.upper[dir] - app->grid.lower[dir], scale = 0.0, err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xc_per[3] = {0.0}, xp[3] = {0.0}, xp_per[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    for (int k = 0; k < cdim; ++k) {
      xc_per[k] = xc[k] + (k == dir ? len : 0.0);
      xp[k] = xc[k];
      xp_per[k] = xc_per[k];
    }
    if (app->has_mapc2p) {
      app->mapc2p(0.0, xc, xp, app->c2p_ctx);
      app->mapc2p(0.0, xc_per, xp_per, app->c2p_ctx);
    }
    struct gkyl_gr_metric_point mp, mp_per;
    gkyl_chart_eval_metric_point(0.0, xp, (double *)&mp, (void *)chart_ctx);
    gkyl_chart_eval_metric_point(0.0, xp_per, (double *)&mp_per, (void *)chart_ctx);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        scale = fmax(scale, fabs(mp.metric[i][j]));
        err = fmax(err, fabs(mp_per.metric[i][j] - mp.metric[i][j]));
      }
    }
  }
  return !(err > 1.0e-10 * scale);
}

// Largest difference from a full turn (2 pi) of the advance of the angle phi of the chart (its
// third coordinate, in the direction the coordinates of the geometry give it) over the extent of
// direction dir, at the cell centers of the local range (with mapc2p, at the coordinates of the
// chart the map gives); 0 when phi does not advance or the grid does not carry it.
static double
vm_fluid_species_chart_turn_error(
  const struct gkyl_vlasov_app *app, const struct gkyl_chart_metric_ctx *chart_ctx, int dir
)
{
  int cdim = app->cdim, dirs[3], iphi = 2;
  gkyl_chart_dirs(chart_ctx->coords, dirs);
  for (int k = 0; k < 3; ++k) {
    iphi = dirs[k] == 2 ? k : iphi;
  }
  double len = app->grid.upper[dir] - app->grid.lower[dir], err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3] = {0.0}, xc_per[3] = {0.0}, xp[3] = {0.0}, xp_per[3] = {0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
    for (int k = 0; k < cdim; ++k) {
      xc_per[k] = xc[k] + (k == dir ? len : 0.0);
      xp[k] = xc[k];
      xp_per[k] = xc_per[k];
    }
    if (app->has_mapc2p) {
      app->mapc2p(0.0, xc, xp, app->c2p_ctx);
      app->mapc2p(0.0, xc_per, xp_per, app->c2p_ctx);
    }
    double advance = fabs(xp_per[iphi] - xp[iphi]);
    err = fmax(err, advance > 0.0 ? fabs(advance - 2.0 * M_PI) : 0.0);
  }
  return err;
}

// Properties of the faces of an edge of the global domain this rank holds, at their surface nodes.
// Whether the chart coordinate of the direction of the edge is constant on them: the dual vector of
// the direction, in the basis of the chart, has no part along the other coordinates. Whether they
// lie on an axis of the chart: its volume element vanishes there (to round-off: sin(pi) is not
// zero) against that of the boundary cell. Whether they lie on a point of the chart: the
// metric along another coordinate of the grid vanishes there (r = 0 of the spherical chart with
// theta in the grid).
static void
vm_fluid_species_chart_edge(
  const struct gkyl_vlasov_app *app, const struct vm_fluid_species *f, int dir, int edge,
  bool *is_coord, bool *is_axis, bool *is_point
)
{
  const struct gkyl_dg_geom *dgg = f->dg_geom;
  const struct gkyl_range *skin = edge == 0 ? &app->lower_skin[dir] : &app->upper_skin[dir];
  int cdim = app->cdim, num_surf_nodes = 1;
  for (int d = 1; d < cdim; ++d) {
    num_surf_nodes *= app->poly_order + 1;
  }
  *is_coord = *is_axis = true;
  *is_point = false;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, skin);
  while (gkyl_range_iter_next(&iter)) {
    int idx[GKYL_MAX_DIM];
    gkyl_copy_int_arr(cdim, iter.idx, idx);
    idx[dir] += edge; // the upper face of a cell is the lower face of the next
    const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, dir, idx);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    double sqrt_det_cell = vm_fluid_species_chart_sqrt_det(&f->chart_ctx, vg[0].x.x);
    for (int s = 0; s < num_surf_nodes; ++s) {
      for (int i = 0; i < 3; ++i) {
        *is_coord = *is_coord && (i == dir || fabs(sg[s].norm.x[i]) < 1.0e-12);
      }
      double sqrt_det = vm_fluid_species_chart_sqrt_det(&f->chart_ctx, sg[s].x.x);
      *is_axis = *is_axis && !(sqrt_det > 1.0e-12 * sqrt_det_cell);
      struct gkyl_gr_metric_point mp, mp_cell;
      gkyl_chart_eval_metric_point(0.0, sg[s].x.x, (double *)&mp, (void *)&f->chart_ctx);
      gkyl_chart_eval_metric_point(0.0, vg[0].x.x, (double *)&mp_cell, (void *)&f->chart_ctx);
      for (int k = 0; k < cdim; ++k) {
        *is_point = *is_point || (k != dir && !(mp.metric[k][k] > 1.0e-12 * mp_cell.metric[k][k]));
      }
    }
  }
}

// Check the physical edges this rank holds of a fluid with records of the map: the projection on the
// basis of the factor of the evolved state, the Jacobian of the map times the volume element of the
// chart or of the spacetime (1/rjac at the nodes of the records), must be positive on them, or no
// positive state has a positive trace there (that of r^2 of the spherical chart on a cell from
// r_min is not for r_min below 0.41 cells). Deferred, not fundamental: a state divided by the factor
// at the nodes before it is taken to the faces has no such limit.
static void
vm_fluid_species_check_edges(const struct gkyl_vlasov_app *app, const struct vm_fluid_species *f)
{
  const struct gkyl_dg_metric_records *rec = f->map_records;
  struct gkyl_array *vol_map = gkyl_array_new(GKYL_USER, rec->vol_map->esznc, rec->vol_map->size);
  gkyl_array_copy(vol_map, rec->vol_map);
  int cdim = app->cdim, nb = app->basis.num_basis, num_nodes = rec->num_vol_nodes;
  double ords[cdim * num_nodes], weights[num_nodes], phi[nb], jac_c[nb];
  gkyl_ndim_ordinates_weights(cdim, ords, weights, rec->num_quad);
  for (int e = 0; e < 2 * cdim; ++e) {
    int d = e % cdim, is_upper = e / cdim;
    bool holds_edge = is_upper ? app->local.upper[d] == app->global.upper[d] :
                                 app->local.lower[d] == app->global.lower[d];
    enum gkyl_topology_edge_type topology = is_upper ? app->topology[d].upper :
                                                       app->topology[d].lower;
    if (!holds_edge || topology != GKYL_TOPOLOGY_PHYSICAL) {
      continue;
    }
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, is_upper ? &app->upper_skin[d] : &app->lower_skin[d]);
    while (gkyl_range_iter_next(&iter)) {
      const struct gkyl_dg_map_vol *map =
        gkyl_array_cfetch(vol_map, rec->map_stride * gkyl_range_idx(&app->local_ext, iter.idx));
      for (int k = 0; k < nb; ++k) {
        jac_c[k] = 0.0;
      }
      for (int n = 0; n < num_nodes; ++n) {
        app->basis.eval(&ords[cdim * n], phi);
        for (int k = 0; k < nb; ++k) {
          jac_c[k] += weights[n] / map[n].rjac * phi[k];
        }
      }
      // The surface nodes: the volume nodes moved along the direction of the edge onto it.
      for (int n = 0; n < num_nodes; ++n) {
        double eta[GKYL_MAX_CDIM], jac = 0.0;
        for (int k = 0; k < cdim; ++k) {
          eta[k] = k == d ? 2.0 * is_upper - 1.0 : ords[cdim * n + k];
        }
        app->basis.eval(eta, phi);
        for (int k = 0; k < nb; ++k) {
          jac += jac_c[k] * phi[k];
        }
        if (!(jac > 0.0)) {
          gkyl_exit("vm_fluid_species: the projection of the Jacobian of the map times the volume "
                    "element of the chart or of the spacetime is not positive on an edge that is "
                    "not on an axis (in the spherical chart, an edge closer to r = 0 than 0.41 "
                    "cells): put the edge on the axis or further from it.");
        }
      }
    }
  }
  gkyl_array_release(vol_map);
}

// A fluid species on the mapping mapc2p: an Euler or isothermal Euler fluid without a field or with
// the standard Maxwell field, without a position map, diffusion or a held background, and not
// static (sources, temperature sources and applied accelerations are checked where they are set
// up). A direction is periodic (the map repeats up to a translation over the period: the geometry
// of the ghost cells is that of the map beyond the domain), has wedge edges (both edges; the map
// repeats up to a rotation over the extent of the direction) or has copy, reflecting, absorbing or
// fixed-function edges (the ghost cells of a fixed-function edge hold the initial condition at the
// positions of the map beyond the domain). The same holds in a chart of flat space (with or
// without mapc2p), with its own edges: an axis where the faces have no area, no wedge edges (the
// angle of the chart is a periodic direction), no absorbing walls, no collisions and no field, and
// a periodic direction over whose extent the metric of the chart repeats. A special relativistic
// Euler fluid (with a rest-mass density or ultra-relativistic) on the mapping mapc2p takes the
// field and the collisions it takes on a uniform grid, and the edges of the Euler fluid without
// absorbing walls; in a chart of flat space it is the general relativistic fluid in Minkowski
// space. A general relativistic fluid on the mapping mapc2p takes the edges of the Euler fluid
// without absorbing walls or wedge edges, with the axis edges of its chart
// (vm_fluid_species_gr_euler_init checks its field).
static void
vm_fluid_species_check_mapped(const struct gkyl_vlasov_app *app, const struct vm_fluid_species *f)
{
  bool is_gr_fluid = vm_fluid_species_is_gr(f->eqn_type);
  bool is_gr_chart = is_gr_fluid && app->vm_geom->chart != GKYL_CHART_CART;
  bool is_sr_fluid = f->eqn_type == GKYL_EQN_SR_EULER || f->eqn_type == GKYL_EQN_SR_ULTRA_REL_EULER;
  if (f->eqn_type != GKYL_EQN_EULER && f->eqn_type != GKYL_EQN_ISO_EULER && !is_gr_fluid &&
      !is_sr_fluid) {
    gkyl_exit("vm_fluid_species: the mapping mapc2p and the charts of flat space take Euler, "
              "isothermal Euler and general relativistic Euler and MHD fluid species, and the "
              "mapping mapc2p special relativistic Euler fluid species (for the other fluid "
              "species use a position map).");
  }
  // The special relativistic kernels take the Cartesian components of the state: in a chart the
  // general relativistic kernels in Minkowski space (the metric of the chart in the recovery and
  // the source of the chart) are that solve.
  if (is_sr_fluid && f->is_chart) {
    gkyl_exit("vm_fluid_species: a special relativistic Euler fluid species in a chart of flat "
              "space (geometry.chart) is the general relativistic one in Minkowski space "
              "(spacetime.metric).");
  }
  // Deferred, not fundamental: the Poisson field has no solve on the mapping, and in a chart the
  // forces of the field on the covariant momentum need the metric.
  if (!is_gr_fluid && app->has_field && (f->is_chart || app->field->field_id != GKYL_FIELD_E_B)) {
    gkyl_exit("vm_fluid_species: the mapping mapc2p takes fluid species without a field or with the "
              "standard Maxwell field (E_B); a chart of flat space takes them without a field.");
  }
  if (!app->pos_map->is_identity) {
    gkyl_exit("vm_fluid_species: the mapping mapc2p does not take a position map.");
  }
  // Deferred, not fundamental: diffusion needs the metric in its second derivative, a held
  // background the Poisson field, and a static species is a partner of collisions or of a field.
  // The projection on the mapping is at the nodes of the geometry, which eval_on_nodes cannot
  // change. In a chart the exchange of collisions needs the inverse metric for the kinetic energy
  // of the covariant momentum.
  if (f->info.diffusion.D || f->info.diffusion.Dij || f->info.background || f->info.is_static ||
      f->info.eval_on_nodes) {
    gkyl_exit("vm_fluid_species: the mapping mapc2p does not take diffusion, a held background, a "
              "static species or eval_on_nodes.");
  }
  if (f->is_chart && f->info.collisions.num_cross_collisions > 0) {
    gkyl_exit("vm_fluid_species: a chart of flat space (geometry.chart) takes no collisions of "
              "fluid species.");
  }
  for (int d = 0; d < app->cdim; ++d) {
    const struct gkyl_vlasov_bcs *bcs = d == 0 ? &f->info.bcx :
                                                 (d == 1 ? &f->info.bcy : &f->info.bcz);
    const enum gkyl_species_bc_type bc[2] = {bcs->lower.type, bcs->upper.type};
    bool is_periodic = false;
    for (int i = 0; i < app->num_periodic_dir; ++i) {
      is_periodic = is_periodic || app->periodic_dirs[i] == d;
    }
    bool is_wedge = bc[0] == GKYL_SPECIES_WEDGE || bc[1] == GKYL_SPECIES_WEDGE;
    for (int e = 0; e < 2; ++e) {
      bool is_allowed = bc[e] == GKYL_SPECIES_COPY || bc[e] == GKYL_SPECIES_REFLECT ||
                        bc[e] == GKYL_SPECIES_FIXED_FUNC;
      // Deferred, not fundamental: the flux of an absorbing wall has no test in a chart. A special
      // or general relativistic fluid has no absorbing wall (its flux is that of the Newtonian
      // Maxwellian), and a general relativistic fluid no wedge edge (the rotation of the
      // components of a general relativistic wedge needs the chart of the spacetime).
      is_allowed = is_allowed ||
                   (f->is_chart || is_gr_chart ?
                      bc[e] == GKYL_SPECIES_AXIS :
                      (!is_gr_fluid && bc[e] == GKYL_SPECIES_WEDGE) ||
                        (!is_gr_fluid && !is_sr_fluid && bc[e] == GKYL_SPECIES_ABSORB));
      if (!is_periodic && !is_allowed) {
        gkyl_exit("vm_fluid_species: with the mapping mapc2p the physical edges take "
                  "GKYL_SPECIES_COPY, GKYL_SPECIES_REFLECT, GKYL_SPECIES_ABSORB or "
                  "GKYL_SPECIES_FIXED_FUNC, and the other edges are periodic or wedge edges "
                  "(GKYL_TOPOLOGY_WEDGE), without absorbing walls for a special or general "
                  "relativistic fluid and without wedge edges for a general relativistic fluid; "
                  "in a chart of flat space the physical edges take "
                  "GKYL_SPECIES_COPY, GKYL_SPECIES_REFLECT or GKYL_SPECIES_FIXED_FUNC, and the "
                  "other edges are periodic or on an axis (GKYL_TOPOLOGY_AXIS, "
                  "GKYL_TOPOLOGY_ORIGIN).");
      }
    }
    double rot[3][3];
    if (!is_periodic && is_wedge &&
        (bc[0] != bc[1] || !vlasov_mapc2p_wedge_rotation(app, d, rot))) {
      gkyl_exit("vm_fluid_species: wedge edges (GKYL_TOPOLOGY_WEDGE) are the two edges of a "
                "direction over whose extent the mapping mapc2p repeats up to a rotation.");
    }
    if (is_periodic && app->has_mapc2p && !vlasov_mapc2p_is_periodic(app, d)) {
      gkyl_exit("vm_fluid_species: with the mapping mapc2p a periodic direction needs a map that "
                "repeats up to a translation over the period.");
    }
    if (is_periodic && f->is_chart && !vm_fluid_species_chart_is_periodic(app, &f->chart_ctx, d)) {
      gkyl_exit("vm_fluid_species: in a chart of flat space a periodic direction needs a metric "
                "that repeats over the period (z or phi of the cylindrical chart, phi of the "
                "spherical chart).");
    }
    // Deferred, not fundamental: a wedge of a chart is the periodic image without a rotation of
    // the components; no run of a chart with phi in the grid tests it.
    if (is_periodic && f->is_chart &&
        vm_fluid_species_chart_turn_error(app, &f->chart_ctx, d) > 1.0e-10) {
      gkyl_exit("vm_fluid_species: in a chart of flat space a periodic direction along phi covers "
                "the full turn (2 pi); a part of the turn is a wedge (GKYL_TOPOLOGY_WEDGE), which "
                "a chart of flat space does not take yet.");
    }
  }
}

void
vm_fluid_species_calc_wall_loss(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  // The mass flux through each absorbing wall this rank holds, integrated over the wall faces of
  // the boundary cells (the flux stored on those faces in this stage), as a particle loss rate.
  int cdim = app->cdim;
  double loss_local = 0.0;
  for (int d = 0; d < cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      if (!f->wall_flux_edge[d + e * cdim]) {
        continue;
      }
      int edge = e == 0 ? -1 : 1;
      const struct gkyl_range *skin = e == 0 ? &app->lower_skin[d] : &app->upper_skin[d];
      gkyl_dg_euler_wall_flux(f->wall_eqn, &app->grid, d, edge, skin, f->wall_flux_int);
      double red[5] = {0.0};
      gkyl_array_reduce_range(f->red_wall_flux, f->wall_flux_int, GKYL_SUM, skin);
      if (app->use_gpu) {
        gkyl_cu_memcpy(red, f->red_wall_flux, sizeof(double[f->num_equations]), GKYL_CU_MEMCPY_D2H);
      } else {
        red[0] = f->red_wall_flux[0];
      }
      // the flux is along the coordinate: outgoing is negative at a lower wall
      loss_local += edge * red[0] / f->mass;
    }
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, &loss_local, &f->wall_loss_rate);
}

// Stationary state of a general relativistic fluid as its initial condition: the conserved state
// of the species, sqrt(gamma) times it, at the coordinates of the chart, as an init function
// gives it.
static void
vm_fluid_species_stationary_init(struct gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  bool is_gr_fluid = vm_fluid_species_is_gr(f->eqn_type);
  if (!is_gr_fluid || !app->vm_geom->spacetime) {
    gkyl_exit("vm_fluid_species: a stationary state (GKYL_PROJ_GR_STATIONARY) is the initial "
              "condition of a general relativistic fluid species on a spacetime.");
  }
  // Deferred, not fundamental: the states at rest and the electric field of a state are those of
  // the frame that does not rotate.
  if (app->vm_geom->chart_ctx.frame_rotation != 0.0) {
    gkyl_exit("vm_fluid_species: a stationary state (GKYL_PROJ_GR_STATIONARY) does not take a "
              "rotating frame.");
  }
  struct gkyl_gr_stationary_inp inp = f->info.stationary;
  inp.chart_ctx = app->vm_geom->chart_ctx;
  f->stationary = gkyl_gr_stationary_cons_new(&inp, f->info.equation);
  f->info.init = gkyl_gr_stationary_cons_eval;
  f->info.ctx = f->stationary;
}

// initialize fluid species object
void
vm_fluid_species_init(struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  int cdim = app->cdim;
  // Only the canonical-PB initialization sets has_poisson; default it here.
  f->has_poisson = false;
  f->can_pb_alpha_cfl_rate = 0.0; // Only Hasegawa-Wakatani sets a nonzero rate below.
  // Setup equation-specific memory and equation type/number of equations based on input table
  f->eqn_type = f->info.equation->type;
  f->stationary = 0;
  if (f->info.proj_id == GKYL_PROJ_GR_STATIONARY) {
    vm_fluid_species_stationary_init(app, f);
  }
  // The mapping mapc2p and the charts of flat space (Euler and isothermal Euler fluids). The
  // general relativistic fluids take the metric of the spacetime of the app in its chart
  // (vm_geom), on the mapping mapc2p at the coordinates of the chart the map gives.
  bool is_gr_fluid = vm_fluid_species_is_gr(f->eqn_type);
  f->is_chart = app->vm_geom->chart != GKYL_CHART_CART && !is_gr_fluid;
  // Deferred, not fundamental: the no-slip ghost of the flat fluids is the mirror image of the
  // boundary cell, which is not a wall at rest in the coordinates of a spacetime with a shift, and
  // does not reverse the normal field of MHD.
  if (is_gr_fluid) {
    const struct gkyl_vlasov_bcs *edge_bcs[3] = {&f->info.bcx, &f->info.bcy, &f->info.bcz};
    for (int d = 0; d < cdim; ++d) {
      if (edge_bcs[d]->lower.type == GKYL_SPECIES_NO_SLIP ||
          edge_bcs[d]->upper.type == GKYL_SPECIES_NO_SLIP) {
        gkyl_exit("vm_fluid_species: a general relativistic fluid species takes no no-slip edge "
                  "(GKYL_SPECIES_NO_SLIP).");
      }
    }
  }
  // Deferred, not fundamental: the spheroidal chart is not orthogonal, which the limiters and the
  // primitive variables of a chart of flat space assume.
  if (f->is_chart && app->vm_geom->chart == GKYL_CHART_SPHEROIDAL) {
    gkyl_exit("vm_fluid_species: Euler and isothermal Euler fluid species take the Cartesian, "
              "cylindrical and spherical charts (geometry.chart).");
  }
  // The chart of the app with the coordinates of its directions and its held coordinates, in flat
  // space.
  f->chart_ctx = app->vm_geom->chart_ctx;
  f->chart_ctx.spacetime = 0;
  f->chart_ctx.frame_rotation = 0.0;
  if (f->is_chart) {
    vm_geom_check_chart_symmetry(app, &f->chart_ctx, 3);
  }
  f->is_mapped = app->has_mapc2p || f->is_chart;
  if (f->is_mapped) {
    vm_fluid_species_check_mapped(app, f);
  }
  // Wedge edges exist on the mapping mapc2p only.
  f->num_wedge_dirs = 0;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    f->wedge_dirs[d] = 0;
    f->wedge_lo[d] = f->wedge_up[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    const struct gkyl_vlasov_bcs *bcs = d == 0 ? &f->info.bcx :
                                                 (d == 1 ? &f->info.bcy : &f->info.bcz);
    const enum gkyl_species_bc_type bc[2] = {bcs->lower.type, bcs->upper.type};
    bool is_periodic = false;
    for (int i = 0; i < app->num_periodic_dir; ++i) {
      is_periodic = is_periodic || app->periodic_dirs[i] == d;
    }
    bool is_wedge = !is_periodic && (bc[0] == GKYL_SPECIES_WEDGE || bc[1] == GKYL_SPECIES_WEDGE);
    if (is_wedge && !f->is_mapped) {
      gkyl_exit("vm_fluid_species: wedge edges (GKYL_TOPOLOGY_WEDGE) need the mapping mapc2p (an "
                "Euler or isothermal Euler fluid).");
    }
    if (is_wedge) {
      f->wedge_dirs[f->num_wedge_dirs++] = d;
    }
  }
  f->num_equations = f->info.equation->num_equations;
  f->equation = gkyl_wv_eqn_acquire(f->info.equation);
  bool is_euler = f->eqn_type == GKYL_EQN_EULER || f->eqn_type == GKYL_EQN_ISO_EULER;
  bool is_sr_euler = f->eqn_type == GKYL_EQN_SR_EULER;
  bool is_sr_ultra_rel_euler = f->eqn_type == GKYL_EQN_SR_ULTRA_REL_EULER;
  bool is_mhd = f->eqn_type == GKYL_EQN_MHD || f->eqn_type == GKYL_EQN_SR_MHD;
  bool is_ten_moment = f->eqn_type == GKYL_EQN_TEN_MOMENT;
  // The Euler family, MHD and the ten-moment equations: the solvers of the faces, the limiters and
  // the position map.
  bool is_euler_family = is_euler || is_sr_euler || is_sr_ultra_rel_euler || is_gr_fluid ||
                         is_mhd || is_ten_moment;
  // On the GPU the equation object of an Euler-family or MHD fluid has its device copy: the device
  // solvers take the equation of state of that copy (Synge tables in device memory).
  if (app->use_gpu && is_euler_family && !gkyl_wv_eqn_is_cu_dev(f->equation)) {
    gkyl_exit(
      "vm_fluid_species: on the GPU the equation object of an Euler, isothermal Euler, SR Euler, GR Euler or MHD fluid must live on the device (create it with use_gpu = true)."
    );
  }
  // Position map: an Euler, isothermal Euler, SR Euler, ultra-relativistic SR Euler, general
  // relativistic, MHD or ten-moment fluid evolves J times its state (the map is separable and J
  // constant in a cell), with the physical state in fluid_no_J. The solvers take the evolved state
  // with the records of the map. Not available for the advection and canonical Poisson-bracket
  // fluids (their kernels and the canonical-PB Poisson solve have no metric) or with fluid
  // diffusion (its kernels take the computational cell size and need the metric of the second
  // derivative).
  f->weight_by_pos_jacob = !app->pos_map->is_identity;
  if (f->weight_by_pos_jacob &&
      (!is_euler_family || f->info.diffusion.D || f->info.diffusion.Dij)) {
    gkyl_exit(
      "vm_fluid_species: on a position map a fluid species must be an Euler, isothermal Euler, SR Euler, ultra-relativistic SR Euler, general relativistic, MHD or ten-moment fluid without diffusion."
    );
  }
  f->fluid_no_J = 0;
  f->coll_share_rhs = 0;
  f->weight_func = vm_fluid_species_weight_identity;
  f->physical_out_func = vm_fluid_species_physical_identity;
  if (f->weight_by_pos_jacob) {
    f->fluid_no_J =
      mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->local_ext.volume);
    f->weight_func = vm_fluid_species_weight_mapped;
    f->physical_out_func = vm_fluid_species_physical_mapped;
  }

  // The records of the geometry of the grid at the p + 1 Gauss-Legendre nodes per direction of the
  // solve (Euler, isothermal Euler and general relativistic fluids): those of the map mapc2p, or
  // without it of the position map or the identity. The solver takes the state (J times the
  // physical state) as it is. The geometry of mapc2p has the curl form of J e^i in 3D on p + 2
  // Gauss-Lobatto nodes per direction (at the 2 Gauss-Legendre nodes per direction of p = 1 the
  // geometry of a map moved rigidly is then the moved geometry, as the ghost cells of a wedge edge
  // need), and the output divides the state by the projection of J. In a chart of flat space the
  // map gives the coordinates of the chart (the identity without mapc2p) and the records hold the
  // metric of the chart at the nodes, with its volume element in the terms of the map. A general
  // relativistic fluid takes the metric of the spacetime of the app at the coordinates the map
  // gives, with the terms of a state that carries sqrt(gamma): the volume element in the terms of
  // the map, the geometry of the volume nodes and the pressure factor.
  f->dg_geom = 0;
  f->map_records = 0;
  f->fluid_no_J_host = 0;
  if (f->is_mapped) {
    f->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &app->grid,
      .range = &app->local_ext,
      .nquad = app->poly_order + 1,
      .ncurl = app->poly_order + 2,
      .mapc2p = app->mapc2p,
      .ctx = app->c2p_ctx,
    });
    f->fluid_no_J =
      mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->local_ext.volume);
    f->fluid_no_J_host =
      app->use_gpu ? mkarr(false, f->num_equations * app->basis.num_basis, app->local_ext.volume) :
                     gkyl_array_acquire(f->fluid_no_J);
    gkyl_array_clear(f->fluid_no_J, 0.0);
    f->physical_out_func = f->is_chart ? vm_fluid_species_physical_chart :
                                         vm_fluid_species_physical_mapc2p;
  }
  if (is_euler_family) {
    f->map_records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &app->grid,
      .conf_basis = &app->basis,
      .range = &app->local_ext,
      .dg_geom = f->dg_geom,
      .jacob_pos = f->weight_by_pos_jacob ? app->pos_map->jacob_pos_host : 0,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
      .metric_func = is_gr_fluid ? app->vm_geom->metric_func :
                     f->is_chart ? gkyl_chart_eval_metric_point :
                                   0,
      .metric_ctx = is_gr_fluid ? app->vm_geom->metric_ctx : &f->chart_ctx,
      .mask = is_gr_fluid ? app->vm_geom->excision_geom_mask : 0,
      .with_center = f->info.limit_fluid,
      .map_with_sqrt_det = f->is_chart,
      .with_fluid_terms = is_gr_fluid,
      .use_gpu = app->use_gpu,
    });
  }
  // The state of the file is the physical one; in a chart of flat space, the physical one times
  // the volume element of the chart (the state without the Jacobian of the map), as the functions
  // of the input give it.
  f->written_func = f->is_chart ? vm_fluid_species_physical_mapc2p : f->physical_out_func;

  // determine which directions are not periodic
  int num_periodic_dir = app->num_periodic_dir, is_np[3] = {1, 1, 1};
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  for (int dir = 0; dir < app->cdim; ++dir) {
    f->lower_bc[dir] = f->upper_bc[dir] = GKYL_SPECIES_COPY;
    if (is_np[dir]) {
      const struct gkyl_vlasov_bcs *bcs = dir == 0 ? &f->info.bcx :
                                                     (dir == 1 ? &f->info.bcy : &f->info.bcz);

      f->lower_bc[dir] = bcs->lower.type;
      f->upper_bc[dir] = bcs->upper.type;
      const enum gkyl_species_bc_type bc[2] = {bcs->lower.type, bcs->upper.type};
      for (int e = 0; e < 2; ++e) {
        bool is_fluid_bc = bc[e] == GKYL_SPECIES_COPY || bc[e] == GKYL_SPECIES_REFLECT ||
                           bc[e] == GKYL_SPECIES_ABSORB || bc[e] == GKYL_SPECIES_NO_SLIP ||
                           bc[e] == GKYL_SPECIES_FIXED_FUNC || bc[e] == GKYL_SPECIES_INFLOW ||
                           bc[e] == GKYL_SPECIES_OPEN || bc[e] == GKYL_SPECIES_WEDGE ||
                           bc[e] == GKYL_SPECIES_AXIS;
        if (!is_fluid_bc) {
          gkyl_exit("vm_fluid_species: the physical edges of a fluid species take "
                    "GKYL_SPECIES_COPY, GKYL_SPECIES_REFLECT, GKYL_SPECIES_ABSORB, "
                    "GKYL_SPECIES_NO_SLIP, GKYL_SPECIES_FIXED_FUNC, GKYL_SPECIES_INFLOW or "
                    "GKYL_SPECIES_OPEN.");
        }
      }
    }
  }

  // Boundary condition of the surface of the excised cells (a copy by default), a flux boundary
  // condition as on an edge; with GKYL_SPECIES_FIXED_FUNC the interface flux with the cells of the
  // rim, which hold the initial condition.
  f->excision_bc = f->info.bc_excision == GKYL_SPECIES_BC_UNSET ? GKYL_SPECIES_COPY :
                                                                  f->info.bc_excision;
  f->excision_flux_bc = GKYL_DG_FLUID_FLUX_BC_COPY;
  if (f->excision_bc == GKYL_SPECIES_REFLECT) {
    f->excision_flux_bc = GKYL_DG_FLUID_FLUX_BC_REFLECT;
  } else if (f->excision_bc == GKYL_SPECIES_FIXED_FUNC) {
    f->excision_flux_bc = GKYL_DG_FLUID_FLUX_BC_NONE;
  } else if (f->excision_bc != GKYL_SPECIES_COPY) {
    gkyl_exit("vm_fluid_species: the surface of the excised cells (bc_excision) takes "
              "GKYL_SPECIES_COPY, GKYL_SPECIES_REFLECT or GKYL_SPECIES_FIXED_FUNC.");
  }

  // Absorbing walls: the boundary flux of an Euler or isothermal Euler fluid (the flux of the
  // particles of the Maxwellian of the boundary cell that move toward the wall), applied by the
  // ranks that hold the edge; every rank records the loss rate (a reduction over all ranks).
  f->has_wall_flux = false;
  f->wall_loss_rate = 0.0;
  for (int d = 0; d < cdim; ++d) {
    bool absorb_lo = f->lower_bc[d] == GKYL_SPECIES_ABSORB;
    bool absorb_up = f->upper_bc[d] == GKYL_SPECIES_ABSORB;
    if ((absorb_lo || absorb_up) && !is_euler) {
      gkyl_exit("vm_fluid_species: absorbing boundaries need an Euler or isothermal Euler fluid.");
    }
    f->has_wall_flux = f->has_wall_flux || absorb_lo || absorb_up;
    f->wall_flux_edge[d] = absorb_lo && app->local.lower[d] == app->global.lower[d];
    f->wall_flux_edge[d + cdim] = absorb_up && app->local.upper[d] == app->global.upper[d];
  }
  // Flux boundary conditions of the edges this rank holds (Euler, isothermal Euler, special and
  // general relativistic, MHD and ten-moment fluids): the absorbing walls, the copy and reflecting
  // edges (the Riemann flux between the trace of the boundary cell and its exterior state), and the
  // axis of a chart (no flux). The fluxes of these edges do not read their ghost cells.
  // With limit_fluid the ghost averages of the limiter mirror the momentum component of the
  // direction of an axis, and in a chart of flat space that of a reflecting edge: the coordinate of
  // that direction must be constant on the edge. Deferred, not fundamental: a surface of another
  // coordinate needs the index of that coordinate in the ghost averages, other walls the frames of
  // their faces in the metric in gkyl_dg_limiter_ghost.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    f->flux_bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
  }
  // A general relativistic fluid in a chart other than the Cartesian one: its axis edges are the
  // edges on which the volume element of the spacetime in the chart vanishes. Deferred, not
  // fundamental: the origin of the spherical chart with more than one grid direction and an axis
  // with three grid directions, where cells of the grid meet in a point or a line, have no run that
  // tests them (with theta in the grid the origin of the spherical chart is unstable for the Euler
  // fluid). The origin of the spherical chart with the grid in r alone is an edge of one cell.
  bool is_gr_chart = is_gr_fluid && app->vm_geom->chart != GKYL_CHART_CART;
  bool has_edge_flux = is_euler || is_sr_euler || is_sr_ultra_rel_euler || is_gr_fluid || is_mhd ||
                       is_ten_moment;
  for (int d = 0; d < cdim; ++d) {
    bool has_origin = app->topology[d].lower == GKYL_TOPOLOGY_ORIGIN ||
                      app->topology[d].upper == GKYL_TOPOLOGY_ORIGIN;
    bool has_axis = app->topology[d].lower == GKYL_TOPOLOGY_AXIS ||
                    app->topology[d].upper == GKYL_TOPOLOGY_AXIS;
    if (is_gr_chart && ((has_origin && cdim > 1) || (has_axis && cdim == 3))) {
      gkyl_exit("vm_fluid_species: general relativistic fluid species take an origin edge "
                "(GKYL_TOPOLOGY_ORIGIN) only with one grid direction, and no axis edge with three "
                "grid directions.");
    }
  }
  for (int d = 0; d < cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_species_bc_type bc = e == 0 ? f->lower_bc[d] : f->upper_bc[d];
      bool holds_edge = e == 0 ? app->local.lower[d] == app->global.lower[d] :
                                 app->local.upper[d] == app->global.upper[d];
      enum gkyl_dg_fluid_flux_bc flux_bc = GKYL_DG_FLUID_FLUX_BC_NONE;
      if (f->wall_flux_edge[d + e * cdim]) {
        flux_bc = GKYL_DG_FLUID_FLUX_BC_ABSORB;
      } else if (has_edge_flux && is_np[d] && holds_edge && bc == GKYL_SPECIES_COPY) {
        flux_bc = GKYL_DG_FLUID_FLUX_BC_COPY;
      } else if (has_edge_flux && is_np[d] && holds_edge && bc == GKYL_SPECIES_REFLECT) {
        flux_bc = GKYL_DG_FLUID_FLUX_BC_REFLECT;
      } else if ((f->is_chart || is_gr_chart) && is_np[d] && holds_edge &&
                 bc == GKYL_SPECIES_AXIS) {
        flux_bc = GKYL_DG_FLUID_FLUX_BC_AXIS;
      }
      f->flux_bc[d + e * cdim] = flux_bc;
      if (bc == GKYL_SPECIES_AXIS && !f->is_chart && !is_gr_chart) {
        gkyl_exit("vm_fluid_species: an axis or origin edge (GKYL_TOPOLOGY_AXIS, "
                  "GKYL_TOPOLOGY_ORIGIN) needs a chart other than the Cartesian one "
                  "(geometry.chart).");
      }
      // On the mapping mapc2p the edges of a general relativistic fluid take the checks of a chart
      // of flat space, at the coordinates of the chart the map gives.
      if (is_gr_chart && is_np[d] && !f->is_mapped) {
        vm_geom_check_chart_axis_edge(app, &app->vm_geom->chart_ctx, d, e, bc == GKYL_SPECIES_AXIS);
      }
      if ((f->is_chart || (is_gr_fluid && f->is_mapped)) && is_np[d] && holds_edge) {
        bool is_coord, is_axis, is_point;
        vm_fluid_species_chart_edge(app, f, d, e, &is_coord, &is_axis, &is_point);
        // Deferred, not fundamental: an edge where the metric along another coordinate of the grid
        // vanishes, so that cells of the grid meet in a point or a line (r = 0 of the spherical
        // chart with theta in the grid; an axis of either chart with phi in the grid). With theta
        // in the grid the solve of the cells that meet at r = 0 of the spherical chart is unstable
        // (it ends in NaN without limit_fluid at the usual CFL fraction and amplifies round-off
        // with it); the cause is open. No run tests an axis with phi in the grid.
        if (is_point) {
          gkyl_exit("vm_fluid_species: a chart of flat space does not take an edge where cells of "
                    "the grid meet in a point or a line: r = 0 of the spherical chart with theta "
                    "in the grid (the solve of the cells that meet there is unstable), or an axis "
                    "with phi in the grid (untested).");
        }
        if (is_axis != (bc == GKYL_SPECIES_AXIS)) {
          gkyl_exit("vm_fluid_species: the axis and origin edges of the topology "
                    "(GKYL_TOPOLOGY_AXIS, GKYL_TOPOLOGY_ORIGIN) are the edges on an axis of the "
                    "chart (r = 0; the poles of the spherical chart), and no other edge.");
        }
        bool is_mirror = bc == GKYL_SPECIES_AXIS || (bc == GKYL_SPECIES_REFLECT && f->is_chart);
        if (f->info.limit_fluid && is_mirror && !is_coord) {
          gkyl_exit("vm_fluid_species: limit_fluid in a chart of flat space or for a general "
                    "relativistic fluid on the mapping mapc2p needs axes, and in a chart of flat "
                    "space reflecting edges, on which the chart coordinate of their direction is "
                    "constant.");
        }
      }
    }
  }

  if (is_euler_family) {
    vm_fluid_species_check_edges(app, f);
  }

  // Numerical fluxes on the faces: the solver of every fluid equation computes the flux of each
  // face once per stage and its surface terms read them.
  f->conf_flux_surf = mkarr(
    app->use_gpu, gkyl_dg_conf_flux_surf_num_comp(&app->basis, f->num_equations),
    app->local_ext.volume
  );
  gkyl_array_clear(f->conf_flux_surf, 0.0);

  // Hooks of the equation (set by the MHD initialization).
  f->rhs_eqn_source_func = vm_fluid_species_rhs_eqn_source_none;
  f->stage_start_func = vm_fluid_species_stage_start_none;

  if (f->eqn_type == GKYL_EQN_ADVECTION) {
    vm_fluid_species_advect_init(vm, app, f);
  } else if (f->eqn_type == GKYL_EQN_EULER || f->eqn_type == GKYL_EQN_ISO_EULER) {
    vm_fluid_species_euler_init(vm, app, f);
  } else if (is_sr_euler) {
    vm_fluid_species_sr_euler_init(vm, app, f);
  } else if (is_sr_ultra_rel_euler) {
    vm_fluid_species_sr_ultra_rel_euler_init(vm, app, f);
  } else if (f->eqn_type == GKYL_EQN_GR_MHD) {
    vm_fluid_species_gr_mhd_init(vm, app, f);
  } else if (is_gr_fluid) {
    vm_fluid_species_gr_euler_init(vm, app, f);
  } else if (is_mhd) {
    vm_fluid_species_mhd_init(vm, app, f);
  } else if (is_ten_moment) {
    vm_fluid_species_ten_moment_init(vm, app, f);
  } else if (f->eqn_type == GKYL_EQN_CAN_PB_INCOMPRESS_EULER ||
             f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_MIMA ||
             f->eqn_type == GKYL_EQN_CAN_PB_HASEGAWA_WAKATANI) {
    // Equation type is a Canonical Poisson Bracket (PB) fluid such as
    // incompressible Euler, Hasegawa-Mima, or Hasegawa-Wakatani.
    vm_fluid_species_can_pb_fluid_init(vm, app, f);
  } else {
    gkyl_exit("vm_fluid_species: a fluid species takes the advection, Euler, isothermal Euler, "
              "SR Euler, ultra-relativistic SR Euler, GR Euler, ultra-relativistic GR Euler, "
              "Newtonian, SR and GR MHD, ten-moment and canonical Poisson-bracket fluid "
              "equations.");
  }

  // Time-stepping methods are common to all Vlasov fluid equation types (the
  // variant inits above set the equation-specific prim_vars/write/etc.).
  f->apply_ic_func = vm_fluid_species_apply_ic_enabled;
  f->rhs_func = vm_fluid_species_rhs_enabled;
  f->step_f_func = vm_fluid_species_step_f_enabled;
  f->combine_func = vm_fluid_species_combine_enabled;
  f->copy_func = vm_fluid_species_copy_range_enabled;
  f->bc_func = vm_fluid_species_apply_bc_enabled;
  f->from_file_func = vm_fluid_species_from_file_enabled;
  f->write_frame_func = f->write_func;
  f->write_integrated_mom_func = vm_fluid_species_write_integrated_mom_enabled;

  // allocate fluid arrays
  f->fluid = mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->local_ext.volume);
  if (f->info.is_static) {
    // A static species has one state: fluid1 and fluidnew are the same array.
    f->fluid1 = gkyl_array_acquire(f->fluid);
    f->fluidnew = gkyl_array_acquire(f->fluid);
  } else {
    f->fluid1 = mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->local_ext.volume);
    f->fluidnew =
      mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->local_ext.volume);
  }

  f->fluid_host = f->fluid;
  if (app->use_gpu) {
    f->fluid_host = mkarr(false, f->num_equations * app->basis.num_basis, app->local_ext.volume);
  }

  // allocate cflrate (scalar array)
  f->cflrate = mkarr(app->use_gpu, 1, app->local_ext.volume);
  if (app->use_gpu) {
    f->omegaCfl_ptr = gkyl_cu_malloc(sizeof(double));
  } else {
    f->omegaCfl_ptr = gkyl_malloc(sizeof(double));
  }

  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[GKYL_MAX_DIM] = {0, 0, 0};

  f->has_diffusion = false;
  f->diffD = NULL;
  if (f->info.diffusion.Dij) {
    f->has_diffusion = true;
    // allocate space for full diffusion tensor
    int szD = cdim * (cdim + 1) / 2;

    f->diffD = mkarr(app->use_gpu, szD * app->basis.num_basis, app->local_ext.volume);
    struct gkyl_array *diffD_host = f->diffD;
    if (app->use_gpu) {
      diffD_host = mkarr(false, szD * app->basis.num_basis, app->local_ext.volume);
    }

    // Evaluate specified diffusion tensor at nodes to insure continuity of the diffusion
    // coefficient (the diffusion kernels do not recover it across cell interfaces)
    struct gkyl_eval_on_nodes *diff_proj = gkyl_eval_on_nodes_new(
      &app->grid, &app->basis, szD, f->info.diffusion.Dij, f->info.diffusion.Dij_ctx
    );
    gkyl_eval_on_nodes_advance(diff_proj, 0.0, &app->local_ext, diffD_host);
    if (app->use_gpu) { // note: diffD_host is same as diffD when not on GPUs
      gkyl_array_copy(f->diffD, diffD_host);
      gkyl_array_release(diffD_host);
    }
    gkyl_eval_on_nodes_release(diff_proj);

    f->diff_slvr_gen =
      gkyl_dg_updater_diffusion_gen_new(&app->grid, &app->basis, &app->local, app->use_gpu);
  } else if (f->info.diffusion.D) {
    f->has_diffusion = true;
    f->info.diffusion.order = f->info.diffusion.order < 2 ? 2 : f->info.diffusion.order;

    int szD = cdim;
    f->diffD = mkarr(app->use_gpu, szD, 1);
    struct gkyl_array *diffD_host = f->diffD;
    if (app->use_gpu) {
      diffD_host = mkarr(false, szD, 1);
    }
    // Set diffusion coefficient in each direction to input value.
    gkyl_array_clear(diffD_host, 0.);
    for (int d = 0; d < cdim; d++) {
      gkyl_array_shiftc(diffD_host, f->info.diffusion.D, d);
    }

    if (app->use_gpu) { // note: diffD_host is same as diffD when not on GPUs
      gkyl_array_copy(f->diffD, diffD_host);
      gkyl_array_release(diffD_host);
    }

    const bool is_zero_flux[GKYL_MAX_CDIM] = {false};

    f->diff_slvr = gkyl_dg_updater_diffusion_fluid_new(
      &app->grid, &app->basis, f->num_equations, NULL, f->info.diffusion.order, is_zero_flux,
      app->use_gpu
    );
  }

  // Initialize applied acceleration for use in force update: that of the input, plus the force of a
  // held background (vm_fluid_species_background.c; zero until the background is captured).
  f->app_accel = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(f->app_accel, 0.0);
  vm_fluid_species_background_init(app, f, &f->bg);
  f->has_app_accel = f->bg.is_held;
  f->app_accel_evolve = false;
  f->app_accel_host = 0;
  f->app_accel_proj = 0;
  f->app_accel_jac = 0;
  // setup applied acceleration
  if (f->info.app_accel) {
    // A force per unit rest mass: the ultra-relativistic gas has no rest mass.
    if (f->eqn_type != GKYL_EQN_EULER && f->eqn_type != GKYL_EQN_ISO_EULER &&
        f->eqn_type != GKYL_EQN_SR_EULER) {
      gkyl_exit("vm_fluid_species: an applied acceleration needs an Euler, isothermal Euler or SR "
                "Euler fluid.");
    }
    // Deferred, not fundamental: in a chart the acceleration is a covector, whose work on the
    // momentum needs the inverse metric in the source kernel.
    if (f->is_chart) {
      gkyl_exit("vm_fluid_species: a chart of flat space (geometry.chart) takes no applied "
                "acceleration.");
    }
    f->has_app_accel = true;
    if (f->info.app_accel_evolve) {
      f->app_accel_evolve = f->info.app_accel_evolve;
    }

    f->app_accel_host = f->app_accel;
    if (app->use_gpu) {
      f->app_accel_host = mkarr(false, 3 * app->basis.num_basis, app->local_ext.volume);
    }
    // Sampled at the physical coordinates of the position map or, on the mapping mapc2p, at the
    // positions of the nodes of the geometry (vm_fluid_species_proj_conf_func), in Cartesian
    // components.
    if (f->is_mapped) {
      f->app_accel_jac = mkarr(false, 3 * app->basis.num_basis, app->local_ext.volume);
    } else {
      f->app_accel_proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
        .grid = &app->grid,
        .basis = &app->basis,
        .qtype = GKYL_GAUSS_QUAD,
        .num_quad = app->basis.poly_order + 1,
        .num_ret_vals = 3,
        .eval = f->info.app_accel,
        .ctx = f->info.app_accel_ctx,
        .c2p_func = vm_pos_c2p,
        .c2p_func_ctx = app->pos_map,
      });
    }
  }

  // Forces in the RHS of the fluid: the Lorentz force of a momentum-carrying fluid when the
  // Maxwell field is coupled explicitly, with the applied acceleration; otherwise the applied
  // acceleration alone. The applied acceleration is always in the RHS, with the pressure gradient
  // it may balance: with the implicit fluid-EM coupling the source solve applies only the Lorentz
  // force (a body force in that solve, unbalanced by the pressure, drives the plasma oscillation).
  f->rhs_force_func = vm_fluid_species_rhs_force_none;
  if (app->has_field && app->use_explicit_sources &&
      (f->eqn_type == GKYL_EQN_EULER || f->eqn_type == GKYL_EQN_ISO_EULER)) {
    f->qmem = mkarr(app->use_gpu, 6 * app->basis.num_basis, app->local_ext.volume);
    f->mom = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
    f->rhs_force_func = vm_fluid_species_rhs_force_em;
    // The evolved field of a position map or of the mapping mapc2p carries the Jacobian: the force
    // takes the physical one.
    if (app->field->weight_by_pos_jacob || app->field->is_mapped) {
      f->em_no_J = mkarr(app->use_gpu, app->field->em->ncomp, app->local_ext.volume);
    }
  } else if (app->has_field && app->use_explicit_sources && f->eqn_type == GKYL_EQN_SR_EULER) {
    f->qmem = mkarr(app->use_gpu, 6 * app->basis.num_basis, app->local_ext.volume);
    f->mom = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
    f->rhs_force_func = vm_fluid_species_rhs_force_em_sr;
    if (app->field->weight_by_pos_jacob || app->field->is_mapped) {
      f->em_no_J = mkarr(app->use_gpu, app->field->em->ncomp, app->local_ext.volume);
    }
  } else if (f->has_app_accel) {
    f->rhs_force_func = f->eqn_type == GKYL_EQN_SR_EULER ? vm_fluid_species_rhs_force_app_accel_sr :
                                                           vm_fluid_species_rhs_force_app_accel;
  }
  if (f->has_app_accel && (is_mhd || f->eqn_type == GKYL_EQN_GR_MHD || is_ten_moment)) {
    // Deferred, not fundamental: the force kernels are those of the Euler state.
    gkyl_exit("vm_fluid_species: an applied acceleration or a held background is not supported "
              "for an MHD or a ten-moment fluid.");
  }
  f->has_explicit_force = f->rhs_force_func != vm_fluid_species_rhs_force_none;
  // A static fluid deposits the current of its fixed state on the Maxwell field (in the stages,
  // or as a known current of the source step of the implicit coupling).
  if (f->info.is_static && app->has_field && app->field->field_id == GKYL_FIELD_E_B && !f->mom &&
      (is_euler || is_sr_euler)) {
    f->mom = mkarr(app->use_gpu, 3 * app->basis.num_basis, app->local_ext.volume);
  }

  // Temperature source (Euler).
  vm_fluid_species_temp_source_init(app, f, &f->tsrc);

  // set species source id
  f->source_id = f->info.source.source_id;
  f->rhs_source_func = f->source_id ? vm_fluid_species_rhs_source_enabled :
                                      vm_fluid_species_rhs_source_disabled;

  // allocate buffer for applying BCs
  long buff_sz = 0;
  // compute buffer size needed
  for (int dir = 0; dir < app->cdim; ++dir) {
    long vol = GKYL_MAX2(app->lower_skin[dir].volume, app->upper_skin[dir].volume);
    buff_sz = buff_sz > vol ? buff_sz : vol;
  }
  f->bc_buffer = mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, buff_sz);
  // Buffers for fixed function BCs on the fluid state.
  for (int d = 0; d < 3; ++d) {
    f->bc_buffer_lo_fixed[d] = f->bc_buffer_up_fixed[d] = 0;
  }
  for (int d = 0; d < app->cdim; ++d) {
    int ncomp = f->num_equations * app->basis.num_basis;
    if (f->lower_bc[d] == GKYL_SPECIES_FIXED_FUNC) {
      f->bc_buffer_lo_fixed[d] = mkarr(app->use_gpu, ncomp, app->lower_ghost[d].volume);
    }
    if (f->upper_bc[d] == GKYL_SPECIES_FIXED_FUNC) {
      f->bc_buffer_up_fixed[d] = mkarr(app->use_gpu, ncomp, app->upper_ghost[d].volume);
    }
  }

  // Inflow and open BCs (special relativistic Euler fluid): the ghost cells are built from the
  // initial condition, held here, and the state of the boundary cell
  // (gkyl_dg_calc_sr_fluid_vars_bc_inflow, _bc_open); the updater of the edge is the copy one
  // (the default below).
  f->bc_inflow_fixed = 0;
  for (int d = 0; d < app->cdim; ++d) {
    bool is_inflow = f->lower_bc[d] == GKYL_SPECIES_INFLOW || f->upper_bc[d] == GKYL_SPECIES_INFLOW;
    bool is_open = f->lower_bc[d] == GKYL_SPECIES_OPEN || f->upper_bc[d] == GKYL_SPECIES_OPEN;
    if (is_inflow || is_open) {
      if (f->eqn_type != GKYL_EQN_SR_EULER) {
        gkyl_exit(
          "vm_fluid_species: inflow and open boundaries need a special relativistic Euler fluid with a rest-mass density (the ghost state is built from its density, its temperature and its equation of state)."
        );
      }
      if (!app->pos_map->is_identity) {
        gkyl_exit("vm_fluid_species: inflow boundaries are not available on a position map.");
      }
      if (!f->bc_inflow_fixed) {
        f->bc_inflow_fixed =
          mkarr(app->use_gpu, f->num_equations * app->basis.num_basis, app->local_ext.volume);
      }
    }
  }

  // Ghost cells: an absorbing wall is a boundary flux that reads no ghost cell, which holds a copy
  // of the boundary cell, as do the ghost cells of the reflecting edges of a general relativistic
  // fluid and of the mapping mapc2p. On the other grids the ghost cells of a reflecting edge hold
  // the mirror image of the boundary cell, which fluid diffusion reads.
  enum gkyl_bc_basic_type bc_reflect = f->is_mapped || is_gr_fluid ? GKYL_BC_COPY :
                                       is_mhd                      ? GKYL_BC_MHD_REFLECT :
                                       is_ten_moment               ? GKYL_BC_TEN_MOMENT_REFLECT :
                                                                     GKYL_BC_EULER_REFLECT;
  // A no-slip wall of MHD is perfectly conducting too: the normal field is odd.
  enum gkyl_bc_basic_type bc_no_slip = is_mhd ? GKYL_BC_MHD_NO_SLIP : GKYL_BC_EULER_NO_SLIP;
  for (int d = 0; d < app->cdim; ++d) {
    // Lower BC updater. Copy BCs by default.
    enum gkyl_bc_basic_type bctype = GKYL_BC_COPY;
    if (f->lower_bc[d] == GKYL_SPECIES_COPY || f->lower_bc[d] == GKYL_SPECIES_ABSORB) {
      bctype = GKYL_BC_COPY;
    } else if (f->lower_bc[d] == GKYL_SPECIES_REFLECT) {
      bctype = bc_reflect;
    } else if (f->lower_bc[d] == GKYL_SPECIES_NO_SLIP) {
      bctype = bc_no_slip;
    } else if (f->lower_bc[d] == GKYL_SPECIES_FIXED_FUNC) {
      bctype = GKYL_BC_FIXED_FUNC;
    }

    f->bc_lo[d] = gkyl_bc_basic_new(
      d, GKYL_LOWER_EDGE, bctype, app->basis_on_dev, &app->lower_skin[d], &app->lower_ghost[d],
      f->fluid->ncomp, app->cdim, app->use_gpu
    );

    // Upper BC updater. Copy BCs by default.
    bctype = GKYL_BC_COPY;
    if (f->upper_bc[d] == GKYL_SPECIES_COPY || f->upper_bc[d] == GKYL_SPECIES_ABSORB) {
      bctype = GKYL_BC_COPY;
    } else if (f->upper_bc[d] == GKYL_SPECIES_REFLECT) {
      bctype = bc_reflect;
    } else if (f->upper_bc[d] == GKYL_SPECIES_NO_SLIP) {
      bctype = bc_no_slip;
    } else if (f->upper_bc[d] == GKYL_SPECIES_FIXED_FUNC) {
      bctype = GKYL_BC_FIXED_FUNC;
    }

    f->bc_up[d] = gkyl_bc_basic_new(
      d, GKYL_UPPER_EDGE, bctype, app->basis_on_dev, &app->upper_skin[d], &app->upper_ghost[d],
      f->fluid->ncomp, app->cdim, app->use_gpu
    );
  }

  // Wedge edges: the momentum of the periodic image in the ghost cells of the edges this rank
  // holds is rotated. The cells beyond the upper edge are those of the lower edge rotated by the
  // rotation of the map over the extent of the direction, the cells beyond the lower edge those of
  // the upper edge rotated by its transpose.
  for (int i = 0; i < f->num_wedge_dirs; ++i) {
    int d = f->wedge_dirs[i];
    double rot[3][3];
    vlasov_mapc2p_wedge_rotation(app, d, rot);
    struct gkyl_dg_bc_wedge_inp wedge_inp = {
      .num_comp = f->num_equations,
      .num_basis = app->basis.num_basis,
      .num_vec = 1,
      .vec_comp = {1},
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

  // Limiters of a stage of the Euler-family fluids.
  f->limiter = 0;
  f->num_lim_ghost = 0;
  if (is_euler_family) {
    vm_fluid_species_limiter_init(app, f, is_np);
  }

  if (f->info.is_static) {
    vm_fluid_species_init_static(app, f);
  }
}

void
vm_fluid_species_apply_ic(gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double t0)
{
  fluid_species->apply_ic_func(app, fluid_species, t0);
}

void
vm_fluid_species_calc_app_accel(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double tm
)
{
  if (fluid_species->app_accel_proj || fluid_species->app_accel_jac) {
    if (fluid_species->app_accel_jac) {
      gkyl_dg_geom_proj_jac(
        fluid_species->dg_geom, &app->basis, &app->local_ext, tm, fluid_species->info.app_accel,
        fluid_species->info.app_accel_ctx, 3, fluid_species->app_accel_jac
      );
      gkyl_dg_geom_divide_jac(
        fluid_species->dg_geom, &app->basis, &app->local_ext, 3, fluid_species->app_accel_jac,
        fluid_species->app_accel_host
      );
    } else {
      gkyl_proj_on_basis_advance(
        fluid_species->app_accel_proj, tm, &app->local_ext, fluid_species->app_accel_host
      );
    }
    // note: app_accel_host is same as app_accel when not on GPUs
    if (app->use_gpu) {
      gkyl_array_copy(fluid_species->app_accel, fluid_species->app_accel_host);
    }
  } else if (fluid_species->has_app_accel) {
    gkyl_array_clear(fluid_species->app_accel, 0.0);
  }
  if (fluid_species->bg.is_held) {
    gkyl_array_accumulate(fluid_species->app_accel, 1.0, fluid_species->bg.accel);
  }
}

void
vm_fluid_species_calc_stage_app_accel(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double tm
)
{
  if (fluid_species->app_accel_evolve && fluid_species->has_explicit_force) {
    vm_fluid_species_calc_app_accel(app, fluid_species, tm);
  }
}

void
vm_fluid_species_apply_positivity(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *fluid
)
{
  fluid_species->positivity_func(app, fluid_species, fluid);
}

void
vm_fluid_species_accumulate_current(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  struct gkyl_array *emout
)
{
  // The fluid array is [rho, rho ux, rho uy, rho uz, E] (no E for isothermal Euler): its momentum
  // block over the mass is the number flux, which carries the Jacobian of the position map as the
  // field does. On the mapping mapc2p the field takes the physical momentum (the quotient of the
  // state by the Jacobian of the fluid at the nodes of the solve) weighted by its own Jacobian.
  // A special relativistic Euler fluid: D v from the node velocities of the stage, on the mapping
  // mapc2p that of the physical state weighted by the Jacobian of the field.
  double qbymeps = fluid_species->charge / (fluid_species->mass * app->field->info.epsilon0);
  if (fluid_species->eqn_type == GKYL_EQN_SR_EULER && fluid_species->is_mapped) {
    gkyl_dg_calc_sr_fluid_vars_mass_flux_physical(
      fluid_species->calc_sr_fluid_vars, &app->local, fluid, fluid_species->sr_prim,
      fluid_species->fluid_no_J
    );
    vm_field_weight_by_jacob(
      app, app->field, &app->local, 3, fluid_species->fluid_no_J, 0, fluid_species->mom
    );
  } else if (fluid_species->eqn_type == GKYL_EQN_SR_EULER) {
    gkyl_dg_calc_sr_fluid_vars_mass_flux(
      fluid_species->calc_sr_fluid_vars, &app->local, fluid, fluid_species->sr_prim,
      fluid_species->mom
    );
  } else if (fluid_species->is_mapped) {
    gkyl_dg_calc_fluid_vars_physical(
      fluid_species->calc_fluid_vars, &app->local, fluid, fluid_species->fluid_no_J
    );
    vm_field_weight_by_jacob(
      app, app->field, &app->local, 3, fluid_species->fluid_no_J, 1, fluid_species->mom
    );
  } else {
    gkyl_array_set_offset(fluid_species->mom, 1.0, fluid, app->basis.num_basis);
  }
  gkyl_array_accumulate_range(emout, -qbymeps, fluid_species->mom, &app->local);
}

void
vm_fluid_species_accumulate_poisson_sources(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid
)
{
  // The first component of the state is the mass density; the source takes the number density.
  for (int p = 0; p < app->field->num_pots; ++p) {
    struct vp_potential *pot = &app->field->pots[p];
    double weight = pot->src_weight(pot, fluid_species->charge, fluid_species->mass);
    gkyl_array_accumulate_range(pot->rho, weight / fluid_species->mass, fluid, &app->local);
  }
}

void
vm_fluid_species_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid
)
{
  fluid_species->prim_vars_func(app, fluid_species, fluid);
}

void
vm_fluid_species_limiter(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *fluid
)
{
  fluid_species->limiter_func(app, fluid_species, fluid);
}

double
vm_fluid_species_rhs(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
)
{
  double dt = fluid_species->rhs_func(app, fluid_species, fluid, em, rhs);
  // A held background: subtract the remainder of the right-hand side on it.
  vm_fluid_species_background_rhs(&fluid_species->bg, rhs);
  return dt;
}

void
vm_fluid_species_rhs_source(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *rhs
)
{
  fluid_species->rhs_source_func(app, fluid_species, rhs);
}

void
vm_fluid_species_step_f(
  struct vm_fluid_species *fluid_species, struct gkyl_array *out, double dt,
  const struct gkyl_array *inp
)
{
  fluid_species->step_f_func(out, dt, inp);
}

void
vm_fluid_species_combine(
  struct vm_fluid_species *fluid_species, struct gkyl_array *out, double c1,
  const struct gkyl_array *arr1, double c2, const struct gkyl_array *arr2,
  const struct gkyl_range *rng
)
{
  fluid_species->combine_func(out, c1, arr1, c2, arr2, rng);
}

void
vm_fluid_species_copy_range(
  struct vm_fluid_species *fluid_species, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
)
{
  fluid_species->copy_func(out, inp, range);
}

// Apply boundary conditions to the fluid state.
void
vm_fluid_species_apply_bc(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species, struct gkyl_array *f
)
{
  fluid_species->bc_func(app, fluid_species, f);
}

// Integrated quantities calculator for different fluid equations.
void
vm_fluid_species_calc_integrated_mom(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm)
{
  f->calc_integrated_mom_func(app, f, tm);
}

// Write method for different fluid equations.
void
vm_fluid_species_write(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame)
{
  if (frame == 0) {
    f->write_func(app, f, tm, frame);
  } else {
    f->write_frame_func(app, f, tm, frame);
  }
  if (f->source_id) {
    vm_fluid_species_source_write(app, f, &f->src, tm, frame);
  }
}

// Read the fluid state from a file.
struct gkyl_app_restart_status
vm_fluid_species_from_file(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const char *fname
)
{
  return fluid_species->from_file_func(app, fluid_species, fname);
}

// Restart from the file of a frame; the integrated moments then append to
// their existing file. A static species has its state in the file of frame 0 only, and the
// status then carries that file's frame and time.
struct gkyl_app_restart_status
vm_fluid_species_read_from_frame(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, int frame
)
{
  int file_frame = fluid_species->info.is_static ? 0 : frame;
  cstr fileNm = cstr_from_fmt("%s-%s_%d.gkyl", app->name, fluid_species->name, file_frame);
  struct gkyl_app_restart_status rstat = vm_fluid_species_from_file(app, fluid_species, fileNm.str);
  cstr_drop(&fileNm);

  fluid_species->is_first_integ_write_call = false;

  return rstat;
}

// Write method for integrated fluid quantities.
void
vm_fluid_species_write_integrated_mom(gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  f->write_integrated_mom_func(app, f);
}

// Release resources for fluid species.
void
vm_fluid_species_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f)
{
  // Release acquired equation object pointer
  // along with other equation specific data.
  gkyl_wv_eqn_release(f->equation);
  f->release_func(app, f);
  if (f->stationary) {
    gkyl_gr_stationary_cons_release(f->stationary);
  }
  vm_fluid_species_coll_cross_release(app, &f->coll_cross);

  // Release solver and fluid arrays for update.
  gkyl_dg_updater_fluid_release(f->advect_slvr);
  gkyl_array_release(f->conf_flux_surf);
  gkyl_array_release(f->fluid);
  gkyl_array_release(f->fluid1);
  gkyl_array_release(f->fluidnew);
  gkyl_array_release(f->bc_buffer);
  if (f->bc_inflow_fixed) {
    gkyl_array_release(f->bc_inflow_fixed);
  }
  for (int d = 0; d < app->cdim; ++d) {
    if (f->bc_buffer_lo_fixed[d]) {
      gkyl_array_release(f->bc_buffer_lo_fixed[d]);
    }
    if (f->bc_buffer_up_fixed[d]) {
      gkyl_array_release(f->bc_buffer_up_fixed[d]);
    }
  }
  gkyl_array_release(f->cflrate);

  if (f->has_diffusion) {
    gkyl_array_release(f->diffD);
    if (f->info.diffusion.Dij) {
      gkyl_dg_updater_diffusion_gen_release(f->diff_slvr_gen);
    } else if (f->info.diffusion.D) {
      gkyl_dg_updater_diffusion_fluid_release(f->diff_slvr);
    }
  }

  gkyl_array_release(f->integ_mom);
  gkyl_dynvec_release(f->integ_diag);

  if (f->qmem) {
    gkyl_array_release(f->qmem);
  }
  if (f->mom) {
    gkyl_array_release(f->mom);
  }
  if (f->em_no_J) {
    gkyl_array_release(f->em_no_J);
  }
  if (f->fluid_no_J) {
    gkyl_array_release(f->fluid_no_J);
  }
  if (f->is_mapped) {
    gkyl_array_release(f->fluid_no_J_host);
    gkyl_dg_geom_release(f->dg_geom);
  }
  if (f->map_records) {
    gkyl_dg_metric_records_release(f->map_records);
  }
  vm_fluid_species_temp_source_release(app, &f->tsrc);
  gkyl_array_release(f->app_accel);
  if (f->app_accel_proj || f->app_accel_jac) {
    if (app->use_gpu) {
      gkyl_array_release(f->app_accel_host);
    }
    if (f->app_accel_proj) {
      gkyl_proj_on_basis_release(f->app_accel_proj);
    }
    if (f->app_accel_jac) {
      gkyl_array_release(f->app_accel_jac);
    }
  }
  vm_fluid_species_background_release(app, &f->bg);

  if (f->source_id) {
    vm_fluid_species_source_release(app, &f->src);
  }

  if (app->use_gpu) {
    gkyl_array_release(f->fluid_host);
    gkyl_cu_free(f->omegaCfl_ptr);
    gkyl_cu_free(f->red_integ_diag);
  } else {
    gkyl_free(f->omegaCfl_ptr);
  }
  // Copy BCs are allocated by default. Need to free.
  for (int d = 0; d < app->cdim; ++d) {
    gkyl_bc_basic_release(f->bc_lo[d]);
    gkyl_bc_basic_release(f->bc_up[d]);
  }
  if (f->limiter) {
    gkyl_dg_fluid_limiter_release(f->limiter);
  }
  for (int i = 0; i < f->num_lim_ghost; ++i) {
    gkyl_dg_limiter_ghost_release(f->lim_ghost[i]);
  }
  for (int d = 0; d < app->cdim; ++d) {
    if (f->wedge_lo[d]) {
      gkyl_dg_bc_wedge_release(f->wedge_lo[d]);
    }
    if (f->wedge_up[d]) {
      gkyl_dg_bc_wedge_release(f->wedge_up[d]);
    }
  }
}
