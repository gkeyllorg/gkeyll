#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_position_map.h>
#include <gkyl_util.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_gk_field_priv.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_comm_io.h>
#include <gkyl_array_average.h>
#include <gkyl_dg_interpolate.h>

#include <assert.h>
#include <float.h>
#include <time.h>

static void
gk_field_fem_projection_par_none(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Do nothing.
}

// Fill the parallel ghost cells of a global (in z) field so that a Dirichlet-ghost parallel
// smoother enforces the twist-shift (TS) BC in a symmetric way, consistent with the TS of the
// fluxes. With U the field in the upper skin cells extended to the upper ghost cells
// ghost_up_r, we impose TS(U) at the lower ghost cells ghost_lo_r and TS^-1(TS(U)) ~ U at the
// upper ghost cells, which projects U onto the "twist-shift" space, i.e. x-y continuous and
// filtered. perpproj_func makes the field in the lower ghost cells continuous in x and y.
static void
gk_field_2x3x_par_ghosts_ts(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_global,
  const struct gkyl_range *ghost_lo_r, const struct gkyl_range *ghost_up_r,
  void (*perpproj_func)(
    const gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr
  )
)
{
  // Fill the upper ghost with the upper skin boundary value.
  gkyl_bc_basic_gyrokinetic_advance(field->gfss_bc_op_core_up, field->bc_buffer, arr_global);
  // Lower ghost = TS(upper ghost), continuous in x and y.
  gkyl_array_copy_range_to_range(arr_global, arr_global, ghost_lo_r, ghost_up_r);
  gkyl_bc_twistshift_advance(field->bc_ts_lo, arr_global, arr_global);
  perpproj_func(app, field, arr_global);
  // Upper ghost = TS^-1(lower ghost).
  gkyl_array_copy_range_to_range(arr_global, arr_global, ghost_up_r, ghost_lo_r);
  gkyl_bc_twistshift_advance(field->bc_ts_up, arr_global, arr_global);
  // Make the upper ghost continuous in x and y (the projection operates on the lower ghost).
  gkyl_array_copy_range_to_range(arr_global, arr_global, ghost_lo_r, ghost_up_r);
  perpproj_func(app, field, arr_global);
  gkyl_array_copy_range_to_range(arr_global, arr_global, ghost_up_r, ghost_lo_r);
  // Lower ghost = TS(upper ghost), continuous in x and y.
  gkyl_bc_twistshift_advance(field->bc_ts_lo, arr_global, arr_global);
  perpproj_func(app, field, arr_global);
}

// Project a DG charge density onto the parallel FEM basis to make it
// continuous along z using different BCs in the core and SOL.
static void
gk_field_fem_projection_par_rho_ts_2x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the DG array.
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_rho_core, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_rho_core, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

static void
gk_field_fem_projection_par_phi_ts_2x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Project a DG potential onto the parallel FEM basis to make it
  // continuous along z using different BCs in the core and SOL.

  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_phi_core, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_phi_core, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

// Project a DG field onto the parallel FEM basis to make it
// continuous along z (or to solve a Poisson equation in 1x),
// using twistshift BCs in the parallel direction.
static void
gk_field_fem_projection_par_phi_ts_3x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Fill the parallel ghost cells to enforce the TS BC.
  int par_dir = app->cdim - 1; // Parallel direction index.
  gk_field_2x3x_par_ghosts_ts(
    app, field, field->rho_c_global_dg, &app->global_lower_ghost[par_dir],
    &app->global_upper_ghost[par_dir], gk_field_ts_fem_perpproj_advance
  );

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_phi_core, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_phi_core, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

static void
gk_field_fem_projection_par_rho_iwl_2x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Project a DG charge density onto the parallel FEM basis to make it
  // continuous along z using different BCs in the core and SOL.

  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the DG array.
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_rho_core, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_rho_core, field->phi_fem);
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_rho_sol, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_rho_sol, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

static void
gk_field_fem_projection_par_phi_iwl_2x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Project a DG potential onto the parallel FEM basis to make it
  // continuous along z using different BCs in the core and SOL.

  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_phi_core, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_phi_core, field->phi_fem);
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_phi_sol, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_phi_sol, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

// Project a DG field onto the parallel FEM basis to make it
// continuous along z (or to solve a Poisson equation in 1x),
// using different BCs in the core and SOL.
static void
gk_field_fem_projection_par_phi_iwl_3x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Fill the core parallel ghost cells to enforce the TS BC.
  gk_field_2x3x_par_ghosts_ts(
    app, field, field->rho_c_global_dg, &app->global_lower_ghost_par_core,
    &app->global_upper_ghost_par_core, gk_field_ts_fem_perpproj_advance
  );

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_phi_core, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_phi_core, field->phi_fem);
  gkyl_fem_parproj_set_rhs(
    field->fem_parproj_phi_sol, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_parproj_phi_sol, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

// Project the DG Apar onto the parallel FEM basis to make it continuous
// along z, using the Apar smoother (no phi bias lines).
static void
gk_field_fem_projection_par_apar(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(field->fem_apar_parproj, field->rho_c_global_dg, field->rho_c_global_dg);
  gkyl_fem_parproj_solve(field->fem_apar_parproj, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

// Project the DG Apar onto the parallel FEM basis to make it continuous
// along z, using twistshift BCs in the parallel direction (same as phi).
static void
gk_field_fem_projection_par_apar_ts_3x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Fill the parallel ghost cells to enforce the TS BC (as for phi).
  int par_dir = app->cdim - 1; // Parallel direction index.
  gk_field_2x3x_par_ghosts_ts(
    app, field, field->rho_c_global_dg, &app->global_lower_ghost[par_dir],
    &app->global_upper_ghost[par_dir], gk_field_ts_fem_perpproj_apar_advance
  );

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(field->fem_apar_parproj, field->rho_c_global_dg, field->rho_c_global_dg);
  gkyl_fem_parproj_solve(field->fem_apar_parproj, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

// Project the DG Apar onto the parallel FEM basis to make it continuous
// along z with a LCFS: periodic in the core, free ends in the SOL.
static void
gk_field_fem_projection_par_apar_iwl_2x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(field->fem_apar_parproj, field->rho_c_global_dg, field->rho_c_global_dg);
  gkyl_fem_parproj_solve(field->fem_apar_parproj, field->phi_fem);
  gkyl_fem_parproj_set_rhs(
    field->fem_apar_parproj_sol, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_apar_parproj_sol, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

// Project the DG Apar onto the parallel FEM basis to make it continuous
// along z with a LCFS: twistshift in the core and the boundary values of the DG
// Apar at the SOL ends (both same as phi).
static void
gk_field_fem_projection_par_apar_iwl_3x(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
  struct gkyl_array *arr_fem
)
{
  // Gather the DG array into a global (in z) array.
  gkyl_comm_array_allgather(app->comm, &app->local, &app->global, arr_dg, field->rho_c_global_dg);

  // Fill the core parallel ghost cells to enforce the TS BC (as for phi).
  gk_field_2x3x_par_ghosts_ts(
    app, field, field->rho_c_global_dg, &app->global_lower_ghost_par_core,
    &app->global_upper_ghost_par_core, gk_field_ts_fem_perpproj_apar_advance
  );

  // Smooth the the DG array.
  gkyl_fem_parproj_set_rhs(field->fem_apar_parproj, field->rho_c_global_dg, field->rho_c_global_dg);
  gkyl_fem_parproj_solve(field->fem_apar_parproj, field->phi_fem);
  gkyl_fem_parproj_set_rhs(
    field->fem_apar_parproj_sol, field->rho_c_global_dg, field->rho_c_global_dg
  );
  gkyl_fem_parproj_solve(field->fem_apar_parproj_sol, field->phi_fem);

  // Copy global, continuous FEM array to a local array.
  gkyl_array_copy_range_to_range(arr_fem, field->phi_fem, &app->local, &field->global_sub_range);
}

static void
gk_field_2x3x_fill_fem_parproj_bias_lines(
  struct gkyl_gyrokinetic_app *app, struct gk_field *gkf, struct gkyl_poisson_bc *poisson_bcs
)
{
  // Create a bias line list that includes the perpendicular BCs if
  // they are Dirichlet, and the bias lines from the input file.

  // Create a temporary biased line list.
  int par_dir = app->cdim - 1; // Parallel direction index.
  int num_bias_line = 0;
  int bl_idx = 0;
  int num_bias_line_in = 0;
  if (gkf->info.bias_line_list) {
    num_bias_line_in = gkf->info.bias_line_list->num_bias_line;
  }

  int num_bc_bias = 4; // Number of biases for Dirichlet BCs below.
  size_t bl_sz = (num_bc_bias + num_bias_line_in) * sizeof(struct gkyl_poisson_bias_line);
  struct gkyl_poisson_bias_line *bias_lines_buff = gkyl_malloc(bl_sz);
  if (poisson_bcs->lo_type[0] == GKYL_POISSON_DIRICHLET) {
    // psi increases towards SOL.
    struct gkyl_poisson_bias_line *bl;
    // Core x boundary at lower z boundary.
    bl = &(bias_lines_buff[bl_idx]);
    bl->perp_dirs[0] = 0;
    bl->perp_dirs[1] = par_dir;
    bl->perp_coords[0] = app->grid.lower[0];
    bl->perp_coords[1] = app->grid.lower[par_dir];
    bl->val = poisson_bcs->lo_value[0].v[0];
    num_bias_line++;
    bl_idx++;
    // Core x boundary at upper z boundary.
    bl = &(bias_lines_buff[bl_idx]);
    bl->perp_dirs[0] = 0;
    bl->perp_dirs[1] = par_dir;
    bl->perp_coords[0] = app->grid.lower[0];
    bl->perp_coords[1] = app->grid.upper[par_dir];
    bl->val = poisson_bcs->lo_value[0].v[0];
    num_bias_line++;
    bl_idx++;
  }
  if (poisson_bcs->up_type[0] == GKYL_POISSON_DIRICHLET) {
    // psi increases towards core.
    struct gkyl_poisson_bias_line *bl;
    // Core x boundary at lower z boundary.
    bl = &(bias_lines_buff[bl_idx]);
    bl->perp_dirs[0] = 0;
    bl->perp_dirs[1] = par_dir;
    bl->perp_coords[0] = app->grid.upper[0];
    bl->perp_coords[1] = app->grid.lower[par_dir];
    bl->val = poisson_bcs->up_value[0].v[0];
    num_bias_line++;
    bl_idx++;
    // Core x boundary at upper z boundary.
    bl = &(bias_lines_buff[bl_idx]);
    bl->perp_dirs[0] = 0;
    bl->perp_dirs[1] = par_dir;
    bl->perp_coords[0] = app->grid.upper[0];
    bl->perp_coords[1] = app->grid.upper[par_dir];
    bl->val = poisson_bcs->up_value[0].v[0];
    num_bias_line++;
    bl_idx++;
  }
  for (int i = 0; i < num_bias_line_in; i++) {
    struct gkyl_poisson_bias_line *bl = &(bias_lines_buff[bl_idx]);
    struct gkyl_poisson_bias_line *bl_inp = &(gkf->info.bias_line_list->bl[i]);
    bl->perp_dirs[0] = bl_inp->perp_dirs[0];
    bl->perp_dirs[1] = bl_inp->perp_dirs[1];
    bl->perp_coords[0] = bl_inp->perp_coords[0];
    bl->perp_coords[1] = bl_inp->perp_coords[1];
    bl->val = bl_inp->val;
    num_bias_line++;
    bl_idx++;
  }

  // Copy temporary bias line list into app.
  bl_sz = GKYL_MAX2(1, num_bias_line) *
          sizeof(struct gkyl_poisson_bias_line); // max avoids allocating 0 memory.
  gkf->fem_parproj_bias_line_list.num_bias_line = num_bias_line;
  gkf->fem_parproj_bias_line_list.bl = gkyl_malloc(bl_sz);
  if (num_bias_line) {
    memcpy(gkf->fem_parproj_bias_line_list.bl, bias_lines_buff, bl_sz);
  }

  gkyl_free(bias_lines_buff);
}

static void
gk_field_2x3x_add_TS_updaters(
  struct gkyl_gyrokinetic_app *app, struct gk_field *gkf, struct gkyl_poisson_bc *poisson_bcs
)
{
  // Allocation ranges and updaters for TS field solve.

  // Parallel smoother for the charge density.
  enum gkyl_fem_parproj_bc_type fem_parproj_bc_rho_core;
  enum gkyl_fem_parproj_bc_type fem_parproj_bc_phi_core;

  if (app->cdim == 2) {
    fem_parproj_bc_rho_core = GKYL_FEM_PARPROJ_PERIODIC;
    fem_parproj_bc_phi_core = GKYL_FEM_PARPROJ_PERIODIC;

    gkf->fem_projection_par_rho_func = gk_field_fem_projection_par_rho_ts_2x;
    gkf->fem_projection_par_phi_func = gk_field_fem_projection_par_phi_ts_2x;
  } else if (app->cdim == 3) {
    // Here fem_parproj_bc_rho is not actually relevant because we don't use gkf->fem_parproj_rho.
    fem_parproj_bc_rho_core = 0;
    fem_parproj_bc_phi_core = GKYL_FEM_PARPROJ_DIRICHLET_GHOST;

    gkf->fem_projection_par_rho_func = gk_field_fem_projection_par;
    gkf->fem_projection_par_phi_func = gk_field_fem_projection_par_phi_ts_3x;

    int num_ghost[] = {1, 1, 1};
    int par_dir = app->cdim - 1; // Parallel direction index.

    // TS BC updater for lower edge.
    struct gkyl_bc_twistshift_inp T_LU_lo = {
      .bc_dir = par_dir,
      .shift_dir = 1, // y shift.
      .shear_dir = 0, // shift varies with x.
      .edge = GKYL_LOWER_EDGE,
      .cdim = app->cdim,
      .bcdir_ext_update_r = &app->global_par_ext,
      .num_ghost = num_ghost, // one ghost per config direction
      .basis = &app->basis,
      .grid = &app->grid,
      .use_gpu = app->use_gpu,
      .upsample_factor = app->core_parallel_bcs.ts_upsample_factor,
      .filter_half_width = app->core_parallel_bcs.ts_filter_half_width,
      .filter_cutoff_wavelength = app->core_parallel_bcs.ts_filter_cutoff_wavelength,
    };
    // User shift functions are projected on the (possibly upsampled) twist-shift grid.
    if (app->core_parallel_bcs.lower_shift_func) {
      T_LU_lo.shift_func = app->core_parallel_bcs.lower_shift_func;
      T_LU_lo.shift_func_ctx = app->core_parallel_bcs.lower_shift_ctx;
    } else {
      T_LU_lo.shift_dg = app->delta_ts_x_lo;
    }
    gkf->bc_ts_lo = gkyl_bc_twistshift_inew(&T_LU_lo);

    // TS BC updater for upper edge.
    struct gkyl_bc_twistshift_inp T_UL_up = {
      .bc_dir = par_dir,
      .shift_dir = 1, // y shift.
      .shear_dir = 0, // shift varies with x.
      .edge = GKYL_UPPER_EDGE,
      .cdim = app->cdim,
      .bcdir_ext_update_r = &app->global_par_ext,
      .num_ghost = num_ghost, // one ghost per config direction
      .basis = &app->basis,
      .grid = &app->grid,
      .use_gpu = app->use_gpu,
      .upsample_factor = app->core_parallel_bcs.ts_upsample_factor,
      .filter_half_width = app->core_parallel_bcs.ts_filter_half_width,
      .filter_cutoff_wavelength = app->core_parallel_bcs.ts_filter_cutoff_wavelength,
    };
    // User shift functions are projected on the (possibly upsampled) twist-shift grid.
    if (app->core_parallel_bcs.upper_shift_func) {
      T_UL_up.shift_func = app->core_parallel_bcs.upper_shift_func;
      T_UL_up.shift_func_ctx = app->core_parallel_bcs.upper_shift_ctx;
    } else {
      T_UL_up.shift_dg = app->delta_ts_x_up;
    }
    gkf->bc_ts_up = gkyl_bc_twistshift_inew(&T_UL_up);

    long buff_sz = app->global_lower_ghost[par_dir].volume;
    gkf->bc_buffer = mkarr(app->use_gpu, app->basis.num_basis, buff_sz);

    gkf->gfss_bc_op_core_up = gkyl_bc_basic_gyrokinetic_new(
      par_dir, GKYL_UPPER_EDGE, GKYL_BC_GK_FIELD_BOUNDARY_VALUE, app->basis_on_dev,
      &app->global_upper_skin[par_dir], &app->global_upper_ghost[par_dir], app->basis.num_basis,
      app->cdim, app->use_gpu
    );

    gkf->gfss_bc_op_core_lo = gkyl_bc_basic_gyrokinetic_new(
      par_dir, GKYL_LOWER_EDGE, GKYL_BC_GK_FIELD_BOUNDARY_VALUE, app->basis_on_dev,
      &app->global_lower_skin[par_dir], &app->global_lower_ghost[par_dir], app->basis.num_basis,
      app->cdim, app->use_gpu
    );
  }

  // Parallel smoother for the charge density.
  gkf->fem_parproj_rho_core = gkyl_fem_parproj_new(
    &app->global, &app->grid, &app->basis, fem_parproj_bc_rho_core, 0, 0, 0, app->use_gpu
  );

  // Fill bias line list for fem_parproj_phi.
  gk_field_2x3x_fill_fem_parproj_bias_lines(app, gkf, poisson_bcs);

  // Parallel smoother for the potential.
  gkf->fem_parproj_phi_core = gkyl_fem_parproj_new(
    &app->global, &app->grid, &app->basis, fem_parproj_bc_phi_core,
    &gkf->fem_parproj_bias_line_list, 0, 0, app->use_gpu
  );
}

static void
gk_field_2x3x_add_IWL_updaters(
  struct gkyl_gyrokinetic_app *app, struct gk_field *gkf, struct gkyl_poisson_bc *poisson_bcs
)
{
  // Allocation ranges and updaters for IWL field solve.

  // Parallel smoother for the charge density.
  enum gkyl_fem_parproj_bc_type fem_parproj_bc_rho_core, fem_parproj_bc_rho_sol;
  enum gkyl_fem_parproj_bc_type fem_parproj_bc_phi_core, fem_parproj_bc_phi_sol;

  if (app->cdim == 2) {
    fem_parproj_bc_rho_core = GKYL_FEM_PARPROJ_PERIODIC;
    fem_parproj_bc_rho_sol = GKYL_FEM_PARPROJ_NONE;
    fem_parproj_bc_phi_core = GKYL_FEM_PARPROJ_PERIODIC;
    fem_parproj_bc_phi_sol = GKYL_FEM_PARPROJ_NONE;

    gkf->fem_projection_par_rho_func = gk_field_fem_projection_par_rho_iwl_2x;
    gkf->fem_projection_par_phi_func = gk_field_fem_projection_par_phi_iwl_2x;
  } else if (app->cdim == 3) {
    // Here fem_parproj_bc_rho is not actually relevant because we don't use gkf->fem_parproj_rho.
    fem_parproj_bc_rho_core = 0;
    fem_parproj_bc_rho_sol = 0;
    fem_parproj_bc_phi_core = GKYL_FEM_PARPROJ_DIRICHLET_GHOST;
    fem_parproj_bc_phi_sol = GKYL_FEM_PARPROJ_DIRICHLET_SKIN;

    gkf->fem_projection_par_rho_func = gk_field_fem_projection_par;
    gkf->fem_projection_par_phi_func = gk_field_fem_projection_par_phi_iwl_3x;

    int par_dir = app->cdim - 1; // Parallel direction index.
    // TS BC updater for up to low TS for the lower edge. This sets ghost_L = T_LU(ghost_L).
    int ghost[] = {1, 1, 1};
    struct gkyl_bc_twistshift_inp T_LU_lo = {
      .bc_dir = par_dir,
      .shift_dir = 1, // y shift.
      .shear_dir = 0, // shift varies with x.
      .edge = GKYL_LOWER_EDGE,
      .cdim = app->cdim,
      .bcdir_ext_update_r = &app->global_par_ext_core,
      .num_ghost = ghost, // one ghost per config direction
      .basis = &app->basis,
      .grid = &app->grid,
      .use_gpu = app->use_gpu,
      .upsample_factor = app->core_parallel_bcs.ts_upsample_factor,
      .filter_half_width = app->core_parallel_bcs.ts_filter_half_width,
      .filter_cutoff_wavelength = app->core_parallel_bcs.ts_filter_cutoff_wavelength,
    };
    // User shift functions are projected on the (possibly upsampled) twist-shift grid.
    if (app->core_parallel_bcs.lower_shift_func) {
      T_LU_lo.shift_func = app->core_parallel_bcs.lower_shift_func;
      T_LU_lo.shift_func_ctx = app->core_parallel_bcs.lower_shift_ctx;
    } else {
      T_LU_lo.shift_dg = app->delta_ts_x_lo;
    }
    gkf->bc_ts_lo = gkyl_bc_twistshift_inew(&T_LU_lo);

    // TS BC updater for low to up TS for the upper edge. This sets ghost_U = T_UL(ghost_U).
    struct gkyl_bc_twistshift_inp T_UL_up = {
      .bc_dir = par_dir,
      .shift_dir = 1, // y shift.
      .shear_dir = 0, // shift varies with x.
      .edge = GKYL_UPPER_EDGE,
      .cdim = app->cdim,
      .bcdir_ext_update_r = &app->global_par_ext_core,
      .num_ghost = ghost, // one ghost per config direction
      .basis = &app->basis,
      .grid = &app->grid,
      .use_gpu = app->use_gpu,
      .upsample_factor = app->core_parallel_bcs.ts_upsample_factor,
      .filter_half_width = app->core_parallel_bcs.ts_filter_half_width,
      .filter_cutoff_wavelength = app->core_parallel_bcs.ts_filter_cutoff_wavelength,
    };
    // User shift functions are projected on the (possibly upsampled) twist-shift grid.
    if (app->core_parallel_bcs.upper_shift_func) {
      T_UL_up.shift_func = app->core_parallel_bcs.upper_shift_func;
      T_UL_up.shift_func_ctx = app->core_parallel_bcs.upper_shift_ctx;
    } else {
      T_UL_up.shift_dg = app->delta_ts_x_up;
    }
    gkf->bc_ts_up = gkyl_bc_twistshift_inew(&T_UL_up);

    long buff_sz =
      GKYL_MAX2(app->global_lower_ghost_par_sol.volume, app->global_lower_ghost_par_core.volume);
    gkf->bc_buffer = mkarr(app->use_gpu, app->basis.num_basis, buff_sz);

    gkf->gfss_bc_op_core_up = gkyl_bc_basic_gyrokinetic_new(
      par_dir, GKYL_UPPER_EDGE, GKYL_BC_GK_FIELD_BOUNDARY_VALUE, app->basis_on_dev,
      &app->global_upper_skin_par_core, &app->global_upper_ghost_par_core, app->basis.num_basis,
      app->cdim, app->use_gpu
    );
  }

  // Parallel smoother for the charge density.
  gkf->fem_parproj_rho_core = gkyl_fem_parproj_new(
    &app->global_core, &app->grid, &app->basis, fem_parproj_bc_rho_core, 0, 0, 0, app->use_gpu
  );
  gkf->fem_parproj_rho_sol = gkyl_fem_parproj_new(
    &app->global_sol, &app->grid, &app->basis, fem_parproj_bc_rho_sol, 0, 0, 0, app->use_gpu
  );

  // Fill bias line list for fem_parproj_phi.
  gk_field_2x3x_fill_fem_parproj_bias_lines(app, gkf, poisson_bcs);

  // Parallel smoother for the potential.
  gkf->fem_parproj_phi_core = gkyl_fem_parproj_new(
    &app->global_core, &app->grid, &app->basis, fem_parproj_bc_phi_core,
    &gkf->fem_parproj_bias_line_list, 0, 0, app->use_gpu
  );
  gkf->fem_parproj_phi_sol = gkyl_fem_parproj_new(
    &app->global_sol, &app->grid, &app->basis, fem_parproj_bc_phi_sol,
    &gkf->fem_parproj_bias_line_list, 0, 0, app->use_gpu
  );
}

static void
gk_field_rhs_poisson_perp_2x3x(
  struct gkyl_gyrokinetic_app *app, struct gk_field *field, double tcurr,
  const struct gkyl_array *fin[]
)
{
  // Smooth the charge density along z.
  field->fem_projection_par_rho_func(app, field, field->rho_c, field->rho_c);

  // Solve the Poisson equation.
  gkyl_fem_poisson_perp_set_rhs(field->fem_poisson_perp, field->rho_c);
  gkyl_fem_poisson_perp_solve(field->fem_poisson_perp, field->phi_smooth);

  // Smooth the potential along z.
  field->fem_projection_par_phi_func(app, field, field->phi_smooth, field->phi_smooth);
}

static void
gk_field_ohm_solve(struct gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out)
{
  struct timespec wst = gkyl_wall_clock();

  gkyl_fem_poisson_perp_update_lhs(
    field->fem_apardot_solver, field->lapWeightAmpere, field->dApartdtSlvr_kSq
  );
  gkyl_fem_poisson_perp_set_rhs(field->fem_apardot_solver, field->currentDensdot);
  gkyl_fem_poisson_perp_solve(field->fem_apardot_solver, out);

  field->remove_em_zonal_func(app, field, field->apardot);

  app->stat.field_apar_solve_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_field_ampere_solve_enabled(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out
)
{
  struct timespec wst = gkyl_wall_clock();

  gkyl_fem_poisson_perp_set_rhs(field->fem_apar_solver, field->currentDens);
  gkyl_fem_poisson_perp_solve(field->fem_apar_solver, out);

  // Smooth Apar along z with the same parallel BCs used during time stepping.
  field->fem_projection_par_apar_func(app, field, out, out);

  app->stat.field_apar_solve_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_field_ampere_solve_none(gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out)
{
  // Do nothing.
}

static void
gk_field_em_rhs_enabled(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *f_in[],
  struct gkyl_array *rhs_in[]
)
{
  gk_field_accumulate_current_dens_dot(app, field, rhs_in);
  gk_field_accumulate_ohms_kSq(app, field, f_in);
  gk_field_ohm_solve(app, field, field->apardot);
}

static void
gk_field_em_rhs_none(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *f_in[],
  struct gkyl_array *rhs_in[]
)
{
  // Do nothing.
}

static void
gk_field_remove_em_zonal_enabled(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *field_array
)
{
  gkyl_array_average_advance(field->fs_avg_op, field_array, field->fs_avg);
  // Hack the conf to phase space dg op to do the 1x substraction over the entire conf space.
  gkyl_dg_mul_conf_phase_op_accumulate_range(
    &field->fs_avg_basis, &app->basis, field_array, -1.0, field->fs_avg, field->fs_avg_conf_one,
    &field->fs_avg_range, &app->local
  );
}

static void
gk_field_em_zonal_component_none(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *field_array
)
{
  // Do nothing.
}

static void
gk_field_fem_release_2x3x(const gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  // Release perpendicular smoother.
  gk_field_ts_fem_perpproj_release(gkf);

  gkyl_array_release(gkf->rho_c);
  gkyl_array_release(gkf->rho_c_global_dg);
  gkyl_array_release(gkf->rho_c_global_smooth);
  gkyl_array_release(gkf->phi_fem);
  gkyl_array_release(gkf->phi_smooth);
  gkyl_array_release(gkf->apar);
  gkyl_array_release(gkf->apardot);

  if (gkf->is_em) {
    gkyl_array_release(gkf->amperesol);
    gkyl_array_release(gkf->apar_curr);
    gkyl_array_release(gkf->apar1);
    gkyl_array_release(gkf->aparnew);
    gkyl_array_release(gkf->apar_smooth_aux);
    gkyl_array_release(gkf->currentDens);
    gkyl_array_release(gkf->currentDensdot);
    gkyl_array_release(gkf->lapWeightAmpere);
    gkyl_array_release(gkf->dApartdtSlvr_kSq);
    gkyl_fem_parproj_release(gkf->fem_apar_parproj);
    if (app->gk_geom->has_LCFS) {
      gkyl_fem_parproj_release(gkf->fem_apar_parproj_sol);
    }
    gkyl_fem_poisson_perp_release(gkf->fem_apar_solver);
    gkyl_fem_poisson_perp_release(gkf->fem_apardot_solver);
    if (app->use_gpu) {
      gkyl_array_release(gkf->apar_host);
      gkyl_array_release(gkf->apardot_host);
      gkyl_array_release(gkf->amperesol_host);
    }
    if (gkf->info.remove_em_zonal) {
      gkyl_array_average_release(gkf->fs_avg_op);
      gkyl_array_release(gkf->fs_avg);
      gkyl_array_release(gkf->fs_avg_conf_one);
      if (app->use_gpu) {
        gkyl_cu_free(gkf->fs_avg_subdir);
      } else {
        gkyl_free(gkf->fs_avg_subdir);
      }
    }
  }

  if (app->use_gpu) {
    gkyl_array_release(gkf->phi_host);
  }

  gkyl_array_release(gkf->epsilon);

  if (gkf->fem_poisson_perp) {
    gkyl_fem_poisson_perp_release(gkf->fem_poisson_perp);
  }
  if (gkf->is_dirichletvar) {
    gkyl_array_release(gkf->phi_bc);
  }

  gkyl_fem_parproj_release(gkf->fem_parproj);

  gkyl_array_integrate_release(gkf->calc_em_energy);

  if (app->gk_geom->has_LCFS) {
    // Release updaters for solve with a LCFS/separatrix.
    gkyl_free(gkf->fem_parproj_bias_line_list.bl);
    gkyl_fem_parproj_release(gkf->fem_parproj_rho_core);
    gkyl_fem_parproj_release(gkf->fem_parproj_phi_core);
    gkyl_fem_parproj_release(gkf->fem_parproj_rho_sol);
    gkyl_fem_parproj_release(gkf->fem_parproj_phi_sol);

    if (app->cdim == 3) {
      gkyl_bc_twistshift_release(gkf->bc_ts_lo);
      gkyl_bc_twistshift_release(gkf->bc_ts_up);
      gkyl_bc_basic_gyrokinetic_release(gkf->gfss_bc_op_core_up);
      gkyl_array_release(gkf->bc_buffer);
    }
  } else if (gkf->bc_par_phi == GKYL_BC_GK_FIELD_TWISTSHIFT) {
    // Release TS updaters.
    gkyl_free(gkf->fem_parproj_bias_line_list.bl);
    gkyl_fem_parproj_release(gkf->fem_parproj_rho_core);
    gkyl_fem_parproj_release(gkf->fem_parproj_phi_core);

    if (app->cdim == 3) {
      gkyl_bc_twistshift_release(gkf->bc_ts_lo);
      gkyl_bc_twistshift_release(gkf->bc_ts_up);
      gkyl_bc_basic_gyrokinetic_release(gkf->gfss_bc_op_core_up);
      gkyl_bc_basic_gyrokinetic_release(gkf->gfss_bc_op_core_lo);
      gkyl_array_release(gkf->bc_buffer);
    }
  }
}

void
gk_field_fem_new_2x3x(struct gkyl_gyrokinetic_app *app, struct gk_field *gkf)
{
  // Create global subrange we'll copy the field solver solution from (into local).
  gkyl_sub_range_intersect(&gkf->global_sub_range, &app->global, &app->local);

  // Allocate arrays for charge density.
  gkf->rho_c = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkf->rho_c_global_dg = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);
  gkf->rho_c_global_smooth = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);

  // Allocate arrays for electrostatic potential.
  gkf->phi_fem = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);
  gkf->phi_smooth = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkf->apar = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkf->apardot = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

  // Setup electromagnetic variables if needed.
  if (gkf->is_em) {
    // Arrays for A_parallel RK stages and Ampere's law solution.
    gkf->apar_curr = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->apar1 = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->aparnew = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->amperesol = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->apar_host = gkf->apar;
    gkf->apardot_host = gkf->apardot;
    gkf->amperesol_host = gkf->amperesol;
    if (app->use_gpu) {
      gkf->apar_host = mkarr(false, app->basis.num_basis, app->local_ext.volume);
      gkf->apardot_host = mkarr(false, app->basis.num_basis, app->local_ext.volume);
      gkf->amperesol_host = mkarr(false, app->basis.num_basis, app->local_ext.volume);
    }

    gkf->apar_smooth_aux = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->currentDens = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->currentDensdot = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkf->lapWeightAmpere =
      mkarr(app->use_gpu, (2 * (app->cdim / 3) + 1) * app->basis.num_basis, app->local_ext.volume);
    gkf->dApartdtSlvr_kSq = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  }

  // Allocate phi_host for I/O.
  gkf->phi_host = gkf->phi_smooth;
  if (app->use_gpu) {
    gkf->phi_host = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  }

  gkf->accumulate_rhoc_func = gk_field_accumulate_rho_c_poisson;

  double polarization_weight = 0.0;
  double polarization_bmag = gkf->info.polarization_bmag ? gkf->info.polarization_bmag :
                                                           app->bmag_ref;
  // Linearized polarization density (adiabatic species have none).
  for (int i = 0; i < gkf->num_rhoc_species; ++i) {
    struct gk_species *gks = &app->species[gkf->rhoc_species_idx[i]];
    polarization_weight +=
      gks->info.polarization_density * gks->info.mass / pow(polarization_bmag, 2);
  }
  // Allocate array for the polarization weight times geometric coefficients.
  gkf->epsilon =
    mkarr(app->use_gpu, (2 * (app->cdim / 3) + 1) * app->basis.num_basis, app->local_ext.volume);

  // Initialize the polarization weight.
  struct gkyl_array *Jgij[3] = {
    app->gk_geom->geo_int.gxxj, app->gk_geom->geo_int.gxyj, app->gk_geom->geo_int.gyyj
  };
  for (int i = 0; i < app->cdim - 2 / app->cdim; i++) {
    gkyl_array_set_offset(gkf->epsilon, polarization_weight, Jgij[i], i * app->basis.num_basis);
  }

  if (gkf->is_em) {
    // Compute the weights in front of the laplacian operator (metric x 1/mu0)
    for (int i = 0; i < app->cdim - 2 / app->cdim; i++) {
      gkyl_array_set_offset(gkf->lapWeightAmpere, 1.0 / gkf->mu0, Jgij[i], i * app->basis.num_basis);
    }
    gkyl_array_set(gkf->apar_energy_fac, -0.5, gkf->lapWeightAmpere);
  }

  bool bc_is_np[GKYL_MAX_CDIM]; // Is the BC in this direction non-periodic?
  for (int d = 0; d < app->cdim; ++d) {
    bc_is_np[d] = true;
  }
  for (int d = 0; d < app->num_periodic_dir; ++d) {
    bc_is_np[app->periodic_dirs[d]] = false;
  }

  // Translate input file BCs into Poisson BCs.
  for (int d = 0; d < app->cdim - 1; d++) {
    if (bc_is_np[d]) {
      struct gkyl_gyrokinetic_bc *bc_lo =
        gk_fetch_bc_with_dir_edge(gkf->info.poisson_bcs, 2 * app->cdim, d, GKYL_LOWER_EDGE);
      if (bc_lo != 0) {
        gkf->poisson_bcs.lo_type[d] = gkyl_gyrokinetic_translate_poisson_bc_type(bc_lo->type);
        for (int i = 0; i < 3; i++) {
          gkf->poisson_bcs.lo_value[d].v[i] = bc_lo->value[i];
        }
      }

      struct gkyl_gyrokinetic_bc *bc_up =
        gk_fetch_bc_with_dir_edge(gkf->info.poisson_bcs, 2 * app->cdim, d, GKYL_UPPER_EDGE);
      if (bc_up != 0) {
        gkf->poisson_bcs.up_type[d] = gkyl_gyrokinetic_translate_poisson_bc_type(bc_up->type);
        for (int i = 0; i < 3; i++) {
          gkf->poisson_bcs.up_value[d].v[i] = bc_up->value[i];
        }
      }
    } else {
      gkf->poisson_bcs.lo_type[d] =
        gkyl_gyrokinetic_translate_poisson_bc_type(GKYL_BC_GK_FIELD_PERIODIC);
      gkf->poisson_bcs.up_type[d] =
        gkyl_gyrokinetic_translate_poisson_bc_type(GKYL_BC_GK_FIELD_PERIODIC);
    }
  }

  // Initialize the Poisson solver. With an adiabatic species the solver needs K, so it is
  // created by gk_field_adiabatic_init.
  gkf->fem_poisson_perp = 0;
  if (!gkf->has_adiabatic_species) {
    gkf->fem_poisson_perp = gkyl_fem_poisson_perp_new(
      &app->local, &app->grid, app->basis, &gkf->poisson_bcs, gkf->info.bias_line_list,
      gkf->epsilon, NULL, app->use_gpu
    );
  }

  gkf->phi_bc = 0;
  gkf->is_dirichletvar = false;
  for (int i = 0; i < 2 * app->cdim; i++) {
    gkf->is_dirichletvar = gkf->is_dirichletvar ||
                           (gkf->info.poisson_bcs[i].type == GKYL_BC_GK_FIELD_DIRICHLET_VARYING ||
                            gkf->info.poisson_bcs[i].type == GKYL_BC_GK_FIELD_DIRICHLET_VARYING);
  }

  if (gkf->is_dirichletvar) {
    // Project the spatially varying BC if the user specifies it.
    gkf->phi_bc = mkarr(app->use_gpu, app->basis.num_basis, app->global_ext.volume);
    struct gkyl_array *phi_bc_ho = mkarr(false, gkf->phi_bc->ncomp, gkf->phi_bc->size);

    for (int d = 0; d < app->cdim; d++) {
      struct gkyl_gyrokinetic_bc *bc_lo =
        gk_fetch_bc_with_dir_edge(gkf->info.poisson_bcs, 2 * app->cdim, d, GKYL_LOWER_EDGE);
      if (bc_lo != 0) {
        if (bc_lo->type == GKYL_BC_GK_FIELD_DIRICHLET_VARYING) {
          gkyl_eval_on_nodes *phibc_proj =
            gkyl_eval_on_nodes_new(&app->grid, &app->basis, 1, bc_lo->aux_profile, bc_lo->aux_ctx);
          gkyl_eval_on_nodes_advance(phibc_proj, 0.0, &app->local_lower_skin[d], phi_bc_ho);
          gkyl_eval_on_nodes_release(phibc_proj);
        }
      }
      struct gkyl_gyrokinetic_bc *bc_up =
        gk_fetch_bc_with_dir_edge(gkf->info.poisson_bcs, 2 * app->cdim, d, GKYL_UPPER_EDGE);
      if (bc_up != 0) {
        if (bc_up->type == GKYL_BC_GK_FIELD_DIRICHLET_VARYING) {
          gkyl_eval_on_nodes *phibc_proj =
            gkyl_eval_on_nodes_new(&app->grid, &app->basis, 1, bc_up->aux_profile, bc_up->aux_ctx);
          gkyl_eval_on_nodes_advance(phibc_proj, 0.0, &app->local_lower_skin[d], phi_bc_ho);
          gkyl_eval_on_nodes_release(phibc_proj);
        }
      }
    }
    gkyl_array_copy(gkf->phi_bc, phi_bc_ho);
    gkyl_array_release(phi_bc_ho);
  }

  // Potential smoothing (in z) updater
  gk_field_fem_parproj_new(app, gkf, NULL);

  gkf->fem_projection_par_rho_func = gk_field_fem_projection_par;
  gkf->fem_projection_par_phi_func = gk_field_fem_projection_par;

  // Setup EM solvers.
  gkf->ampere_solve = gk_field_ampere_solve_none;
  gkf->em_rhs_func = gk_field_em_rhs_none;
  gkf->remove_em_zonal_func = gk_field_em_zonal_component_none;
  gkf->fem_projection_par_apar_func = gk_field_fem_projection_par_none;
  if (gkf->is_em) {
    // Translate input file BCs into Ampere BCs.
    for (int d = 0; d < app->cdim - 1; d++) {
      if (bc_is_np[d]) {
        struct gkyl_gyrokinetic_bc *bc_lo =
          gk_fetch_bc_with_dir_edge(gkf->info.ampere_bcs, 2 * app->cdim, d, GKYL_LOWER_EDGE);
        if (bc_lo != 0) {
          gkf->ampere_bcs.lo_type[d] = gkyl_gyrokinetic_translate_poisson_bc_type(bc_lo->type);
          for (int i = 0; i < 3; i++) {
            gkf->ampere_bcs.lo_value[d].v[i] = bc_lo->value[i];
          }
        }

        struct gkyl_gyrokinetic_bc *bc_up =
          gk_fetch_bc_with_dir_edge(gkf->info.ampere_bcs, 2 * app->cdim, d, GKYL_UPPER_EDGE);
        if (bc_up != 0) {
          gkf->ampere_bcs.up_type[d] = gkyl_gyrokinetic_translate_poisson_bc_type(bc_up->type);
          for (int i = 0; i < 3; i++) {
            gkf->ampere_bcs.up_value[d].v[i] = bc_up->value[i];
          }
        }
      } else {
        gkf->ampere_bcs.lo_type[d] =
          gkyl_gyrokinetic_translate_poisson_bc_type(GKYL_BC_GK_FIELD_PERIODIC);
        gkf->ampere_bcs.up_type[d] =
          gkyl_gyrokinetic_translate_poisson_bc_type(GKYL_BC_GK_FIELD_PERIODIC);
      }
    }
    // FEM solver for Ampere equation (solved at IC only).
    gkf->fem_apar_solver = gkyl_fem_poisson_perp_new(
      &app->local, &app->grid, app->basis, &gkf->ampere_bcs, 0, gkf->lapWeightAmpere, NULL,
      app->use_gpu
    );
    // FEM solver for Ohm's law (evolves d(Apart)/dt).
    gkf->fem_apardot_solver = gkyl_fem_poisson_perp_new(
      &app->local, &app->grid, app->basis, &gkf->ampere_bcs, 0, gkf->lapWeightAmpere,
      gkf->dApartdtSlvr_kSq, app->use_gpu
    );

    // We have to advance the updater once to be able to update the kSq later.
    gkyl_fem_poisson_perp_set_rhs(gkf->fem_apardot_solver, gkf->currentDensdot);
    gkyl_fem_poisson_perp_solve(gkf->fem_apardot_solver, gkf->apardot);

    gkf->ampere_solve = gk_field_ampere_solve_enabled;
    gkf->em_rhs_func = gkf->info.is_apar_static ? gk_field_em_rhs_none : gk_field_em_rhs_enabled;

    if (gkf->info.remove_em_zonal) {
      gkf->remove_em_zonal_func = gk_field_remove_em_zonal_enabled;
      // define the reduced range and basis for averaging along x only
      struct gkyl_rect_grid grid_x;
      gkyl_rect_grid_init(&grid_x, 1, &app->grid.lower[0], &app->grid.upper[0], &app->grid.cells[0]);
      int ghost_x[] = {1};
      gkyl_create_grid_ranges(&grid_x, ghost_x, &gkf->fs_avg_range_ext, &gkf->fs_avg_range);
      gkyl_cart_modal_serendip(&gkf->fs_avg_basis, 1, app->basis.poly_order);
      // create and run the array average updater to average y and z
      // Not that in 2x, it will only average over z.
      int avg_dim_yz[] = {0, 1, 1};
      struct gkyl_array_average_inp inp_avg_xyz_to_x = {
        .grid = &app->grid,
        .basis = app->basis,
        .basis_avg = gkf->fs_avg_basis,
        .local = &app->local,
        .local_avg = &gkf->fs_avg_range,
        .local_avg_ext = &gkf->fs_avg_range_ext,
        .weight = app->gk_geom->geo_int.jacobgeo,
        .avg_dim = avg_dim_yz,
        .use_gpu = app->use_gpu,
      };
      int fs_avg_subdir[GKYL_MAX_CDIM];
      fs_avg_subdir[0] = 0; // Average along x only, so subdir is just 0.
      if (app->use_gpu) {
        gkf->fs_avg_subdir = gkyl_cu_malloc(GKYL_MAX_CDIM * sizeof(int));
        gkyl_cu_memcpy(
          gkf->fs_avg_subdir, fs_avg_subdir, GKYL_MAX_CDIM * sizeof(int), GKYL_CU_MEMCPY_H2D
        );
      } else {
        gkf->fs_avg_subdir = gkyl_malloc(GKYL_MAX_CDIM * sizeof(int));
        for (int i = 0; i < GKYL_MAX_CDIM; i++) {
          gkf->fs_avg_subdir[i] = fs_avg_subdir[i];
        }
      }
      gkf->fs_avg_op = gkyl_array_average_inew(&inp_avg_xyz_to_x);
      gkf->fs_avg = mkarr(app->use_gpu, gkf->fs_avg_basis.num_basis, gkf->fs_avg_range_ext.volume);
      gkf->fs_avg_conf_one = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
      double dg_norm = pow(sqrt(2.0), app->basis.ndim);
      gkyl_array_shiftc_range(gkf->fs_avg_conf_one, dg_norm, 0, &app->local);
    }
  }

  // Updater for field energy calculation.
  gkyl_array_set(gkf->es_energy_fac, 0.5, gkf->epsilon);
  gkf->calc_em_energy = gkyl_array_integrate_new(
    &app->grid, &app->basis, 1, GKYL_ARRAY_INTEGRATE_OP_EPS_GRADPERP_SQ, app->use_gpu
  );

  gkf->bc_par_phi = 0;
  // Deterime if we need IWL or TWISTSHIFT BCs on phi fro the species BCs.
  for (int s = 0; s < app->num_species; s++) {
    struct gk_species *gks = &app->species[s];
    for (int i = 0; i < 2 * app->cdim; i++) {
      if (gks->info.bcs[i].dir == app->cdim - 1 &&
          gks->info.bcs[i].type == GKYL_BC_GK_SPECIES_TWISTSHIFT) {
        gkf->bc_par_phi = GKYL_BC_GK_FIELD_TWISTSHIFT;
        break;
      }
    }
    if (gkf->bc_par_phi) {
      break;
    }
  }

  gk_field_ts_fem_perpproj_check_input(app, gkf);

  if (app->gk_geom->has_LCFS) {
    // Updaters to enforce twist-and-shift and sheath BCs.
    gk_field_2x3x_add_IWL_updaters(app, gkf, &gkf->poisson_bcs);
  } else if (gkf->bc_par_phi == GKYL_BC_GK_FIELD_TWISTSHIFT) {
    // Updaters to enforce twist-and-shift BCs.
    gk_field_2x3x_add_TS_updaters(app, gkf, &gkf->poisson_bcs);
  }

  // Initialize perpendicular smoother.
  gk_field_ts_fem_perpproj_new(app, gkf);

  if (gkf->is_em) {
    // FEM smoother for Apar.
    if (app->gk_geom->has_LCFS) {
      if (app->cdim == 2) {
        gkf->fem_parproj_ampere_bc = GKYL_FEM_PARPROJ_PERIODIC;
        gkf->fem_projection_par_apar_func = gk_field_fem_projection_par_apar_iwl_2x;
      } else {
        gkf->fem_parproj_ampere_bc = GKYL_FEM_PARPROJ_DIRICHLET_GHOST;
        gkf->fem_projection_par_apar_func = gk_field_fem_projection_par_apar_iwl_3x;
      }
      gkf->fem_apar_parproj = gkyl_fem_parproj_new(
        &app->global_core, &app->grid, &app->basis, gkf->fem_parproj_ampere_bc, 0, 0, 0,
        app->use_gpu
      );
      gkf->fem_apar_parproj_sol = gkyl_fem_parproj_new(
        &app->global_sol, &app->grid, &app->basis, GKYL_FEM_PARPROJ_DIRICHLET_SKIN, 0, 0, 0,
        app->use_gpu
      );
    } else {
      // Periodic along z unless the parallel direction is not periodic (twist-shift below).
      gkf->fem_parproj_ampere_bc = GKYL_FEM_PARPROJ_NONE;
      for (int d = 0; d < app->num_periodic_dir; ++d) {
        if (app->periodic_dirs[d] == app->cdim - 1) {
          gkf->fem_parproj_ampere_bc = GKYL_FEM_PARPROJ_PERIODIC;
        }
      }
      gkf->fem_projection_par_apar_func = gk_field_fem_projection_par_apar;
      if (gkf->bc_par_phi == GKYL_BC_GK_FIELD_TWISTSHIFT) {
        if (app->cdim == 2) {
          // 2x TS reduces to periodic in z.
          gkf->fem_parproj_ampere_bc = GKYL_FEM_PARPROJ_PERIODIC;
        } else {
          gkf->fem_parproj_ampere_bc = GKYL_FEM_PARPROJ_DIRICHLET_GHOST;
          gkf->fem_projection_par_apar_func = gk_field_fem_projection_par_apar_ts_3x;
        }
      }
      gkf->fem_apar_parproj = gkyl_fem_parproj_new(
        &app->global, &app->grid, &app->basis, gkf->fem_parproj_ampere_bc, 0, 0, 0, app->use_gpu
      );
    }
  }

  // Set the pointer to the function that computes phi.
  gkf->rhs_phi_func = gk_field_rhs_poisson_perp_2x3x;

  // Set pointer to function that releases memory.
  gkf->release_func = gk_field_fem_release_2x3x;
}
