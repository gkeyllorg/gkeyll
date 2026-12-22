#include <gkyl_tok_geo_priv.h>
#include <gkyl_gyrokinetic_xptcut_optimize_priv.h>
#include <gkyl_gyrokinetic_geometry_interface_priv.h>
#include <gkyl_gyrokinetic_geometry_diag_priv.h>
#include <gkyl_efit.h>
#include <gkyl_gk_block_geom.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_dg_basis_ops.h>
#include <gkyl_elem_type_priv.h>
#include <gkyl_efit.h>
#include <gkyl_gyrokinetic_multib.h>
#include <gkyl_gyrokinetic_multib_priv.h>
#include <gkyl_multib_conn.h>
#include <gkyl_null_comm.h>
#include <gkyl_rho_wall_adjust_priv.h>
#include <gkyl_tok_geo_wall_trial_priv.h>
#include <gkyl_tok_geo_priv.h>
#include <gkyl_tok_geo_optional_priv.h>
#include <gkyl_gk_geometry_tok_opoint_priv.h>

#include <mpack.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Convert a physical reference edge to the field-aligned computational edge.
enum gkyl_edge_loc
gyrokinetic_multib_tok_edge(
  const struct gkyl_gyrokinetic_multib_app *app, int bid, int dir, enum gkyl_edge_loc edge
)
{
  int par_dir = gkyl_gk_block_geom_ndim(app->gk_block_geom) - 1;
  if (dir == par_dir && app->tok_theta_reversed[bid]) {
    return edge == GKYL_LOWER_EDGE ? GKYL_UPPER_EDGE : GKYL_LOWER_EDGE;
  }
  return edge;
}

// Clone user topology and orient numerical-tokamak block edges along B_p.
// Physical block names/plate callbacks retain their meaning; user objects are not mutated.
static void
multib_tok_orient_blocks(
  const struct gkyl_gk_block_geom *input, struct gkyl_gyrokinetic_multib_app *app
)
{
  int ndim = gkyl_gk_block_geom_ndim(input), count = gkyl_gk_block_geom_num_blocks(input);
  int par_dir = ndim - 1;
  app->tok_theta_reversed = gkyl_calloc(count, sizeof(bool));
  app->gk_block_geom = gkyl_gk_block_geom_new(ndim, count);
  for (int b = 0; b < count; ++b) {
    const struct gkyl_gk_block_geom_info *info = gkyl_gk_block_geom_get_block(input, b);
    if (info->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK ||
        info->geometry.geometry_id == GKYL_GEOMETRY_FROMFILE) {
      struct gkyl_efit *efit = gkyl_efit_new(&info->geometry.efit_info);
      app->tok_theta_reversed[b] = efit->sibry < efit->simag;
      gkyl_efit_release(efit);
    }
  }
  for (int b = 0; b < count; ++b) {
    const struct gkyl_gk_block_geom_info *src = gkyl_gk_block_geom_get_block(input, b);
    struct gkyl_gk_block_geom_info dst = *src;
    for (int d = 0; d < ndim; ++d) {
      for (int e = 0; e < 2; ++e) {
        int output_edge = d == par_dir && app->tok_theta_reversed[b] ? 1 - e : e;
        struct gkyl_target_edge target = src->connections[d][e];
        if (target.edge != GKYL_PHYSICAL) {
          bool target_flip = app->tok_theta_reversed[target.bid];
          int upper = target.edge >= GKYL_UPPER_POSITIVE;
          int negative = target.edge == GKYL_LOWER_NEGATIVE || target.edge == GKYL_UPPER_NEGATIVE;
          if (target.dir == par_dir && target_flip) {
            upper = !upper;
          }
          // Tangential theta also reverses on radial block interfaces.
          if (d != par_dir && target.dir != par_dir && app->tok_theta_reversed[b] != target_flip) {
            negative = !negative;
          }
          target.edge = 1 + 2 * upper + negative;
        }
        dst.connections[d][output_edge] = target;
      }
    }
    gkyl_gk_block_geom_set_block(app->gk_block_geom, b, &dst);
  }
  app->block_topo = gkyl_gk_block_geom_topo(app->gk_block_geom);
  assert(gkyl_block_topo_check_consistency(app->block_topo));
}

// Compute total number of ranges specified by cuts.
static inline int
calc_cuts(int ndim, const int *cuts)
{
  int tc = 1;
  for (int d = 0; d < ndim; ++d) {
    tc *= cuts[d];
  }
  return tc;
}

// Simple linear search to check if val occurs in lst.
static bool
has_int(int n, int val, const int *lst)
{
  for (int i = 0; i < n; ++i) {
    if (val == lst[i]) {
      return true;
    }
  }
  return false;
}

// Compute total and maximum number of cuts.
static void
calc_tot_and_max_cuts(const struct gkyl_gk_block_geom *gk_block_geom, int tot_max[2])
{
  int ndim = gkyl_gk_block_geom_ndim(gk_block_geom);
  int num_blocks = gkyl_gk_block_geom_num_blocks(gk_block_geom);

  int max_cuts = 0, tot_cuts = 0;
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_gk_block_geom_info *bgi = gkyl_gk_block_geom_get_block(gk_block_geom, i);
    int ncuts = calc_cuts(ndim, bgi->cuts);
    max_cuts = ncuts > max_cuts ? ncuts : max_cuts;
    tot_cuts += ncuts;
  }
  tot_max[0] = tot_cuts;
  tot_max[1] = max_cuts;
}

/**
 * Build a block on its requested backend or in an explicit CPU preparation stage.
 *
 * @param mbinp Borrowed multiblock input.
 * @param bid Global block ID.
 * @param mbapp Parent ownership and communicator declarations.
 * @param bgi Block geometry declaration.
 * @param write_geometry Whether to publish geometry files.
 * @param trial Optional disposable wall-trial status.
 * @param host_stage Build CPU objects and suppress publication for optimization.
 * @param prepared Optional validated host app to reuse instead of retracing.
 * @return Owned geometry-only app, or NULL on recoverable refusal.
 */
static struct gkyl_gyrokinetic_app *
singleb_app_new_geom_backend(
  const struct gkyl_gyrokinetic_multib *mbinp, int bid,
  const struct gkyl_gyrokinetic_multib_app *mbapp, const struct gkyl_gk_block_geom_info *bgi,
  bool write_geometry, struct tok_wall_trial *trial, bool host_stage,
  const struct gkyl_gyrokinetic_app *prepared
)
{
  // For kinetic simulations, block dimension defined configuration-space dimensionality.
  int cdim = gkyl_gk_block_geom_ndim(mbapp->gk_block_geom);
  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);

  // Construct top-level single-block input on the heap; this struct is large
  // enough to overflow the default stack in geometry-only multiblock tests.
  struct gkyl_gk *app_inp = gkyl_calloc(1, sizeof(*app_inp));

  strcpy(app_inp->name, mbinp->name);
  if (num_blocks > 1) {
    cstr app_name = cstr_from_fmt("%s_b%d", mbinp->name, bid);
    strcpy(app_inp->name, app_name.str);
    cstr_drop(&app_name);
  }

  // Set the configuration-space extents, cells, and geometry.
  app_inp->cdim = cdim;
  for (int i = 0; i < cdim; ++i) {
    app_inp->lower[i] = bgi->lower[i];
    app_inp->upper[i] = bgi->upper[i];
    app_inp->cells[i] = bgi->cells[i];
  }

  // Store the arc interval on the geometry used to construct this block.
  app_inp->geometry = bgi->geometry;
  if (host_stage || prepared || app_inp->geometry.tok_grid_info.relaxed_xptcut_optimizer_trial) {
    app_inp->geometry.set_gk_geometry = NULL;
  }
  // Built-in maps are finalized only during geometry construction.
  app_inp->geometry.tok_grid_info.check_opoints =
    bgi->geometry.position_map_info.id != GKYL_PMAP_USER_INPUT &&
    bgi->geometry.position_map_info.id != GKYL_PMAP_USER_INPUT_W_DERIVATIVE;
  if (prepared) {
    for (int d = 0; d < cdim; ++d) {
      app_inp->lower[d] = prepared->grid.lower[d];
      app_inp->upper[d] = prepared->grid.upper[d];
    }
  } else if (app_inp->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK ||
             app_inp->geometry.geometry_id == GKYL_GEOMETRY_FROMFILE) {
    gkyl_gk_geometry_tok_set_grid_extents(
      app_inp->geometry.efit_info, &app_inp->geometry.tok_grid_info, &app_inp->lower[cdim - 1],
      &app_inp->upper[cdim - 1]
    );
    if (!app_inp->geometry.tok_grid_info.relaxed_xptcut_optimizer_trial) {
      gkyl_gk_block_geom_reset_block_extents(
        mbapp->gk_block_geom, bid, app_inp->lower, app_inp->upper
      );
    }
  }

  int num_species = app_inp->num_species = mbinp->num_species;
  int num_neut_species = app_inp->num_neut_species = mbinp->num_neut_species;
  // The geometry needs to know which neutral species are kinetic (velocity cells).
  for (int i = 0; i < num_neut_species; ++i) {
    const struct gkyl_gyrokinetic_multib_neut_species *nsp = &mbinp->neut_species[i];
    app_inp->neut_species[i].vdim = nsp->vdim;
    for (int v = 0; v < nsp->vdim; ++v) {
      app_inp->neut_species[i].cells[v] = nsp->cells[v];
    }
  }

  app_inp->poly_order = mbinp->poly_order;
  app_inp->basis_type = mbinp->basis_type;
  app_inp->cfl_frac = mbinp->cfl_frac;
  app_inp->cfl_frac_omegaH = mbinp->cfl_frac_omegaH;
  app_inp->diagnostics = mbinp->diagnostics;

  struct gkyl_comm *comm = host_stage ? gkyl_comm_acquire_host(mbapp->block_comms[bid]) :
                                        gkyl_comm_acquire(mbapp->block_comms[bid]);

  struct gkyl_app_parallelism_inp parallel_inp = {};
  parallel_inp.use_gpu = !host_stage && mbinp->use_gpu;
  for (int d = 0; d < cdim; ++d) {
    parallel_inp.cuts[d] = bgi->cuts[d];
  }
  parallel_inp.comm = comm;
  // Copy parallelism input into app input.
  memcpy(&app_inp->parallelism, &parallel_inp, sizeof(struct gkyl_app_parallelism_inp));

  app_inp->num_periodic_dir = mbinp->num_periodic_dir;
  for (int i = 0; i < mbinp->cdim; i++) {
    app_inp->periodic_dirs[i] = mbinp->periodic_dirs[i];
  }

  app_inp->metadata.num_attributes = mbapp->io_meta_basic_len;
  app_inp->metadata.attributes = mbapp->io_meta_basic;

  struct gkyl_gyrokinetic_app *app =
    gyrokinetic_app_new_geom_prepared(app_inp, true, write_geometry, trial, prepared);
  gkyl_comm_release(comm);
  gkyl_free(app_inp);
  return app;
}

struct gkyl_gyrokinetic_app *
gyrokinetic_multib_app_new_geom_from_block(
  const struct gkyl_gyrokinetic_multib *mbinp, int bid,
  const struct gkyl_gyrokinetic_multib_app *mbapp, const struct gkyl_gk_block_geom_info *bgi,
  bool write_geometry, struct tok_wall_trial *trial
)
{
  return singleb_app_new_geom_backend(mbinp, bid, mbapp, bgi, write_geometry, trial, false, NULL);
}

struct gkyl_gyrokinetic_app *
gyrokinetic_multib_app_new_geom_host(
  const struct gkyl_gyrokinetic_multib *mbinp, int bid,
  const struct gkyl_gyrokinetic_multib_app *mbapp, const struct gkyl_gk_block_geom_info *bgi
)
{
  return singleb_app_new_geom_backend(mbinp, bid, mbapp, bgi, false, NULL, true, NULL);
}

struct gkyl_gyrokinetic_app *
gyrokinetic_multib_app_new_geom_from_host(
  const struct gkyl_gyrokinetic_multib *mbinp, int bid,
  const struct gkyl_gyrokinetic_multib_app *mbapp, const struct gkyl_gyrokinetic_app *prepared
)
{
  return singleb_app_new_geom_backend(
    mbinp, bid, mbapp, gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, bid), false, NULL, false,
    prepared
  );
}

static struct gkyl_gyrokinetic_app *
singleb_app_new_geom(
  const struct gkyl_gyrokinetic_multib *mbinp, int bid,
  const struct gkyl_gyrokinetic_multib_app *mbapp
)
{
  const struct gkyl_gk_block_geom_info *bgi =
    gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, bid);
  if (gyrokinetic_xptcut_requested(mbapp)) {
    return gyrokinetic_multib_app_new_geom_host(mbinp, bid, mbapp, bgi);
  }
  return gyrokinetic_multib_app_new_geom_from_block(mbinp, bid, mbapp, bgi, false, NULL);
}

// Construct single-block App solver for given block ID.
static void
singleb_app_new_solver(
  const struct gkyl_gyrokinetic_multib *mbinp, int bid,
  const struct gkyl_gyrokinetic_multib_app *mbapp, struct gkyl_gyrokinetic_app *app
)
{
  // For kinetic simulations, block dimension defined configuration-space dimensionality.
  int cdim = gkyl_gk_block_geom_ndim(mbapp->gk_block_geom);
  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);

  const struct gkyl_gk_block_geom_info *bgi =
    gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, bid);

  // Construct top-level single-block input on the heap; this struct is large
  // enough to overflow the default stack in multiblock solver construction.
  struct gkyl_gk *app_inp = gkyl_calloc(1, sizeof(*app_inp));

  // Set the configuration-space extents, cells.
  app_inp->cdim = cdim;
  for (int i = 0; i < cdim; ++i) {
    app_inp->lower[i] = bgi->lower[i];
    app_inp->upper[i] = bgi->upper[i];
    app_inp->cells[i] = bgi->cells[i];
  }

  int num_species = app_inp->num_species = mbinp->num_species;
  int num_neut_species = app_inp->num_neut_species = mbinp->num_neut_species;

  app_inp->poly_order = mbinp->poly_order;
  app_inp->basis_type = mbinp->basis_type;
  app_inp->cfl_frac = mbinp->cfl_frac;
  app_inp->cfl_frac_omegaH = mbinp->cfl_frac_omegaH;
  app_inp->diagnostics = mbinp->diagnostics;
  app_inp->eirene = mbinp->eirene;

  for (int i = 0; i < num_species; ++i) {
    const struct gkyl_gyrokinetic_multib_species *sp = &mbinp->species[i];

    struct gkyl_gyrokinetic_species species_inp = {};
    strcpy(species_inp.name, sp->name);

    species_inp.charge = sp->charge;
    species_inp.mass = sp->mass;

    // Velocity-space information
    int vdim = species_inp.vdim = sp->vdim;
    for (int v = 0; v < vdim; ++v) {
      species_inp.lower[v] = sp->lower[v];
      species_inp.upper[v] = sp->upper[v];
      species_inp.cells[v] = sp->cells[v];
    }
    species_inp.mapc2p = sp->mapc2p;

    // Species physics modules.
    species_inp.collisionless = sp->collisionless;
    species_inp.collisions = sp->collisions;
    species_inp.anomalous_diffusion = sp->anomalous_diffusion;
    species_inp.radiation = sp->radiation;
    species_inp.react = sp->react;
    species_inp.react_neut = sp->react_neut;

    // Species diagnostics
    species_inp.num_diag_moments = sp->num_diag_moments;
    for (int n = 0; n < species_inp.num_diag_moments; ++n) {
      species_inp.diag_moments[n] = sp->diag_moments[n];
    }
    species_inp.num_integrated_diag_moments = sp->num_integrated_diag_moments;
    for (int n = 0; n < species_inp.num_integrated_diag_moments; ++n) {
      species_inp.integrated_diag_moments[n] = sp->integrated_diag_moments[n];
    }
    species_inp.time_rate_diagnostics = sp->time_rate_diagnostics;
    species_inp.num_balance_diags = sp->num_balance_diags;
    for (int n = 0; n < species_inp.num_balance_diags; ++n) {
      species_inp.balance_diags[n] = sp->balance_diags[n];
    }
    species_inp.boundary_flux_diagnostics = sp->boundary_flux_diagnostics;

    // Choose proper block-specific species input.
    const struct gkyl_gyrokinetic_multib_species_pb *sp_pb = &sp->blocks[0];
    if (!sp->duplicate_across_blocks) {
      for (int i = 0; i < num_blocks; ++i) {
        if (bid == sp->blocks[i].block_id) {
          sp_pb = &sp->blocks[i];
          break;
        }
      }
    }
    species_inp.projection = sp_pb->projection;
    species_inp.source = sp_pb->source;
    species_inp.polarization_density = sp_pb->polarization_density;

    // By default, skip BCs altogether.
    for (int i = 0; i < 2 * GKYL_MAX_CDIM; i++) {
      species_inp.bcs[i].type = GKYL_BC_GK_SKIP;
    }

    int pardir = cdim - 1;
    int num_below =
      gkyl_multib_conn_get_num_connected(mbapp->block_topo, bid, pardir, 0, GKYL_CONN_BELOW);
    int num_above =
      gkyl_multib_conn_get_num_connected(mbapp->block_topo, bid, pardir, 0, GKYL_CONN_ABOVE);

    int bc_count_sp[num_blocks];
    for (int i = 0; i < num_blocks; i++) {
      bc_count_sp[i] = 0;
    }

    if (cdim == 3) {
      if (num_below > 0) {
        species_inp.bcs[bc_count_sp[bid]].dir = pardir;
        species_inp.bcs[bc_count_sp[bid]].edge = GKYL_LOWER_EDGE;
        species_inp.bcs[bc_count_sp[bid]].type = GKYL_BC_GK_SPECIES_TWISTSHIFT;
        bc_count_sp[bid] += 1;
      }

      if (num_above > 0) {
        species_inp.bcs[bc_count_sp[bid]].dir = pardir;
        species_inp.bcs[bc_count_sp[bid]].edge = GKYL_UPPER_EDGE;
        species_inp.bcs[bc_count_sp[bid]].type = GKYL_BC_GK_SPECIES_TWISTSHIFT;
        bc_count_sp[bid] += 1;
      }
    }

    // Set species physical BCs.
    for (int i = 0; i < sp->num_physical_bcs; ++i) {
      if (bid == sp->bcs[i].bidx) {
        species_inp.bcs[bc_count_sp[bid]].dir = sp->bcs[i].dir;
        species_inp.bcs[bc_count_sp[bid]].edge =
          gyrokinetic_multib_tok_edge(mbapp, bid, sp->bcs[i].dir, sp->bcs[i].edge);
        species_inp.bcs[bc_count_sp[bid]].type = sp->bcs[i].type;
        species_inp.bcs[bc_count_sp[bid]].aux_profile = sp->bcs[i].aux_profile;
        species_inp.bcs[bc_count_sp[bid]].aux_ctx = sp->bcs[i].aux_ctx;
        species_inp.bcs[bc_count_sp[bid]].projection = sp->bcs[i].projection;
        for (int k = 0; k < 3; ++k) {
          species_inp.bcs[bc_count_sp[bid]].value[k] = sp->bcs[i].value[k];
        }

        bc_count_sp[bid] += 1;
      }
    }

    // Copy species input into app input.
    memcpy(&app_inp->species[i], &species_inp, sizeof(struct gkyl_gyrokinetic_species));
  }

  for (int i = 0; i < num_neut_species; ++i) {
    const struct gkyl_gyrokinetic_multib_neut_species *nsp = &mbinp->neut_species[i];

    struct gkyl_gyrokinetic_neut_species neut_species_inp = {};
    strcpy(neut_species_inp.name, nsp->name);

    neut_species_inp.mass = nsp->mass;
    neut_species_inp.is_static = nsp->is_static;

    // Velocity space information (neutrals are 3V)
    int vdim = neut_species_inp.vdim = nsp->vdim;
    for (int v = 0; v < vdim; ++v) {
      neut_species_inp.lower[v] = nsp->lower[v];
      neut_species_inp.upper[v] = nsp->upper[v];
      neut_species_inp.cells[v] = nsp->cells[v];
    }
    neut_species_inp.mapc2p = nsp->mapc2p;

    // Neutral species physics modules
    neut_species_inp.react_neut = nsp->react_neut;

    neut_species_inp.time_rate_diagnostics = nsp->time_rate_diagnostics;
    neut_species_inp.num_balance_diags = nsp->num_balance_diags;
    for (int d = 0; d < nsp->num_balance_diags; d++) {
      neut_species_inp.balance_diags[d] = nsp->balance_diags[d];
    }

    // Neutral species diagnostics
    neut_species_inp.num_diag_moments = nsp->num_diag_moments;
    for (int n = 0; n < neut_species_inp.num_diag_moments; ++n) {
      neut_species_inp.diag_moments[n] = nsp->diag_moments[n];
    }

    // choose proper block-specific species input
    const struct gkyl_gyrokinetic_multib_neut_species_pb *nsp_pb = &nsp->blocks[0];
    if (!nsp->duplicate_across_blocks) {
      for (int i = 0; i < num_blocks; ++i) {
        if (bid == nsp->blocks[i].block_id) {
          nsp_pb = &nsp->blocks[i];
          break;
        }
      }
    }
    neut_species_inp.projection = nsp_pb->projection;
    neut_species_inp.source = nsp_pb->source;

    // By default, skip BCs altogether.
    for (int i = 0; i < 2 * GKYL_MAX_CDIM; i++) {
      neut_species_inp.bcs[i].type = GKYL_BC_GK_SKIP;
    }

    // Set species physical BCs.
    int bc_count_nsp[num_blocks];
    for (int i = 0; i < num_blocks; i++) {
      bc_count_nsp[i] = 0;
    }

    for (int i = 0; i < nsp->num_physical_bcs; ++i) {
      if (bid == nsp->bcs[i].bidx) {
        neut_species_inp.bcs[bc_count_nsp[bid]].dir = nsp->bcs[i].dir;
        neut_species_inp.bcs[bc_count_nsp[bid]].edge =
          gyrokinetic_multib_tok_edge(mbapp, bid, nsp->bcs[i].dir, nsp->bcs[i].edge);
        neut_species_inp.bcs[bc_count_nsp[bid]].type = nsp->bcs[i].type;
        neut_species_inp.bcs[bc_count_nsp[bid]].aux_profile = nsp->bcs[i].aux_profile;
        neut_species_inp.bcs[bc_count_nsp[bid]].aux_ctx = nsp->bcs[i].aux_ctx;
        neut_species_inp.bcs[bc_count_nsp[bid]].projection = nsp->bcs[i].projection;
        for (int k = 0; k < 3; ++k) {
          neut_species_inp.bcs[bc_count_nsp[bid]].value[k] = nsp->bcs[i].value[k];
        }

        bc_count_nsp[bid] += 1;
      }
    }

    // Copy neutral species input into app input.
    memcpy(
      &app_inp->neut_species[i], &neut_species_inp, sizeof(struct gkyl_gyrokinetic_neut_species)
    );
  }

  // Initialize the single-block field solver (only used for num_blocks=1).
  const struct gkyl_gyrokinetic_multib_field *fld = &mbinp->field;
  struct gkyl_gyrokinetic_field field_inp = {};
  field_inp.gkfield_id = fld->gkfield_id;
  field_inp.kperpSq = fld->kperpSq;
  field_inp.time_rate_diagnostics = fld->time_rate_diagnostics;

  // Boltzmann electron inputs.
  field_inp.electron_mass = fld->electron_mass;
  field_inp.electron_charge = fld->electron_charge;
  field_inp.electron_temp = fld->electron_temp;

  // BCs.
  for (int d = 0; d < cdim; d++) {
    for (int i = 0; i < 2; i++) {
      // Set it to Dirichlet first, reset below. This avoids problems in
      // creating the single block field solve, which may not be used.
      field_inp.poisson_bcs[2 * d + i].dir = d;
      field_inp.poisson_bcs[2 * d + i].edge = i == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      field_inp.poisson_bcs[2 * d + i].type = GKYL_BC_GK_FIELD_DIRICHLET;
      for (int k = 0; k < 3; ++k) {
        field_inp.poisson_bcs[i].value[k] = -1.0e3;
      }
    }
  }

  for (int i = 0; i < fld->num_physical_bcs; i++) {
    if (bid == fld->bcs[i].bidx) {
      struct gkyl_gyrokinetic_bc *bc_curr = gk_fetch_bc_with_dir_edge(
        field_inp.poisson_bcs, 2 * cdim, fld->bcs[i].dir,
        gyrokinetic_multib_tok_edge(mbapp, bid, fld->bcs[i].dir, fld->bcs[i].edge)
      );
      bc_curr->type = fld->bcs[i].type;
      bc_curr->aux_profile = fld->bcs[i].aux_profile;
      bc_curr->aux_ctx = fld->bcs[i].aux_ctx;
      for (int k = 0; k < 3; ++k) {
        bc_curr->value[k] = fld->bcs[i].value[k];
      }
    }
  }

  const struct gkyl_gyrokinetic_multib_field_pb *fld_pb = &fld->blocks[0];
  // Choose proper block-specific field input.
  if (!fld->duplicate_across_blocks) {
    for (int i = 0; i < num_blocks; ++i) {
      if (bid == fld->blocks[i].block_id) {
        const struct gkyl_gyrokinetic_multib_field_pb *fld_pb = &fld->blocks[i];
        break;
      }
    }
  }

  if (!fld->duplicate_across_blocks) {
    for (int i = 0; i < num_blocks; ++i) {
      if (bid == fld->blocks[i].block_id) {
        fld_pb = &fld->blocks[i];
        break;
      }
    }
  }

  field_inp.polarization_bmag = fld_pb->polarization_bmag ? fld_pb->polarization_bmag :
                                                            mbapp->bmag_ref;
  field_inp.kperpSq = fld_pb->kperpSq;
  field_inp.time_rate_diagnostics = fld_pb->time_rate_diagnostics;

  // Copy field input into app input.
  memcpy(&app_inp->field, &field_inp, sizeof(struct gkyl_gyrokinetic_field));

  gkyl_gyrokinetic_app_new_solver(app_inp, app);
  gkyl_free(app_inp);
}

// The grid's psi values are the MAPPED ones: tok_geo applies maps[0] to psi
// before using it. Sampling the raw computational bounds therefore inspects
// surfaces the grid does not have, and goes wrong in both directions -- passing
// a domain that cannot be built, and refusing one that can while naming a psi
// the grid never uses.
//
// Only some maps can be evaluated this early. USER_INPUT carries the caller's
// own function and is usable immediately; the constant-dB and X-point maps are
// installed by gkyl_position_map_optimize, which needs the geometry this check
// runs before. Returns NULL when the map cannot be resolved yet, so callers can
// say the check is advisory rather than assert a verdict they cannot support.
static mc2nu_t
tok_preflight_radial_map(const struct gkyl_gk_block_geom_info *bi, void **ctx)
{
  const struct gkyl_position_map_inp *pmi = &bi->geometry.position_map_info;
  *ctx = pmi->ctxs[0];
  if (!pmi->maps[0]) {
    return 0; // unset: identity, and raw == mapped
  }
  if (pmi->id == GKYL_PMAP_USER_INPUT || pmi->id == GKYL_PMAP_USER_INPUT_W_DERIVATIVE) {
    return pmi->maps[0];
  }
  return 0;
}

// True when a map exists but cannot be resolved at preflight time.
static bool
tok_preflight_map_unresolved(const struct gkyl_gk_block_geom_info *bi)
{
  const struct gkyl_position_map_inp *pmi = &bi->geometry.position_map_info;
  return pmi->id != GKYL_PMAP_USER_INPUT && pmi->id != GKYL_PMAP_USER_INPUT_W_DERIVATIVE;
}

// One-entry operation cache: consecutive equal declarations share immutable data.
struct multib_preflight_cache {
  const struct gkyl_efit_inp *input; // Borrowed declaration; stable for this preflight.
  struct gkyl_efit *efit; // Owned equilibrium shared by block-local helpers.
  struct tok_critical_points points; // Owned immutable critical-point catalogue.
  bool points_ready; // True after a complete scan, including an empty catalogue.
};

/**
 * Compare all equilibrium inputs, including polygon contents rather than addresses.
 *
 * @param a First declaration, or NULL for an empty cache.
 * @param b Requested declaration.
 * @return True when the immutable equilibrium inputs agree.
 */
static bool
multib_preflight_same_efit(const struct gkyl_efit_inp *a, const struct gkyl_efit_inp *b)
{
  if (!a || strcmp(a->filepath, b->filepath) || a->eqdsk_cocos_index != b->eqdsk_cocos_index ||
      a->rz_poly_order != b->rz_poly_order || a->flux_poly_order != b->flux_poly_order ||
      a->reflect != b->reflect || a->use_gpu != b->use_gpu || a->is_verbose != b->is_verbose ||
      a->xpt_bound_n != b->xpt_bound_n) {
    return false;
  }
  for (int k = 0; k < a->xpt_bound_n; ++k) {
    if (!a->xpt_bound_R || !a->xpt_bound_Z || !b->xpt_bound_R || !b->xpt_bound_Z ||
        a->xpt_bound_R[k] != b->xpt_bound_R[k] || a->xpt_bound_Z[k] != b->xpt_bound_Z[k]) {
      return false;
    }
  }
  return true;
}

/**
 * Release cached equilibrium and catalogue after all borrowed helpers are released.
 *
 * @param cache Operation-owned cache; empty caches are accepted.
 */
static void
multib_preflight_cache_release(struct multib_preflight_cache *cache)
{
  tok_geometry_critical_points_release(&cache->points);
  if (cache->efit) {
    gkyl_efit_release(cache->efit);
  }
  *cache = (struct multib_preflight_cache){0};
}

/**
 * Construct block-local state with operation-scoped equilibrium reuse.
 *
 * @param cache Operation-owned cache.
 * @param input Immutable equilibrium declaration.
 * @param grid Block-specific tracing options; never cached or shared.
 * @return Owned block-local helper borrowing the cached equilibrium, or NULL.
 */
static struct gkyl_tok_geo *
multib_preflight_geo(
  struct multib_preflight_cache *cache, const struct gkyl_efit_inp *input,
  const struct gkyl_tok_geo_grid_inp *grid
)
{
  if (!multib_preflight_same_efit(cache->input, input)) {
    multib_preflight_cache_release(cache);
    cache->efit = gkyl_efit_new(input);
    cache->input = input;
  }
  return tok_geo_new_from_efit(cache->efit, grid);
}

// Check each equilibrium and physical block independently. Built-in position maps
// are checked after initialization; an unresolved early check is never a PASS.
static bool
gyrokinetic_multib_opoint_preflight(const struct gkyl_gyrokinetic_multib *inp)
{
  struct multib_preflight_cache cache = {0};
  const struct gkyl_gk_block_geom *bg = inp->gk_block_geom;
  bool verbose = gkyl_gk_block_geom_is_verbose(bg);
  int ndim = gkyl_gk_block_geom_ndim(bg);
  for (int b = 0; b < gkyl_gk_block_geom_num_blocks(bg); ++b) {
    const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(bg, b);
    if (bi->geometry.geometry_id != GKYL_GEOMETRY_TOKAMAK) {
      continue;
    }
    // The EFIT reader historically asserts on missing files. Refuse cleanly here.
    FILE *input = fopen(bi->geometry.efit_info.filepath, "r");
    if (!input) {
      fprintf(
        stderr,
        "GKYL_OPOINT_PREFLIGHT status=FAIL block=%d reason=equilibrium_unreadable file=%s\n", b,
        bi->geometry.efit_info.filepath
      );
      multib_preflight_cache_release(&cache);
      return false;
    }
    fclose(input);
    struct gkyl_tok_geo_grid_inp block = bi->geometry.tok_grid_info;
    block.is_verbose |= verbose;
    struct gkyl_tok_geo *geo = multib_preflight_geo(&cache, &bi->geometry.efit_info, &block);
    if (!geo) {
      fprintf(
        stderr, "GKYL_OPOINT_PREFLIGHT status=FAIL block=%d reason=equilibrium_construction\n", b
      );
      multib_preflight_cache_release(&cache);
      return false;
    }
    const struct gkyl_position_map_inp *map = &bi->geometry.position_map_info;
    bool deferred = tok_preflight_map_unresolved(bi);
    bool ok = true;
    if (deferred) {
      if (verbose) {
        fprintf(
          stdout,
          "GKYL_OPOINT_PREFLIGHT status=DEFERRED block=%d reason=position_map_not_resolved_yet\n", b
        );
      }
    } else {
      // Use the same augmentation as construction: 1x supplies psi through world[0].
      struct gkyl_rect_grid grid;
      gkyl_rect_grid_init(&grid, ndim, bi->lower, bi->upper, bi->cells);
      struct gkyl_gk_geometry_inp geometry = {0};
      memcpy(geometry.world, bi->geometry.world, sizeof geometry.world);
      block.cgrid = ndim == 3 ? grid : gkyl_gk_geometry_augment_grid(grid, geometry);
      gkyl_cart_modal_serendip(&block.cbasis, 3, 1);
      struct gkyl_position_map *pmap = gkyl_position_map_null_new();
      for (int d = 0; d < 3; ++d) {
        if (map->maps[d]) {
          pmap->maps[d] = map->maps[d];
          pmap->ctxs[d] = map->ctxs[d];
        }
      }
      if (!cache.points_ready) {
        cache.points_ready = tok_geometry_critical_points(geo->efit, 32, &cache.points);
      }
      ok = cache.points_ready &&
           tok_geometry_check_opoints_catalogue(geo, &block, pmap, ndim, true, &cache.points);
      gkyl_position_map_release(pmap);
    }
    gkyl_tok_geo_release(geo);
    if (!ok) {
      fprintf(stderr, "GKYL_OPOINT_PREFLIGHT status=FAIL block=%d\n", b);
      multib_preflight_cache_release(&cache);
      return false;
    }
  }
  multib_preflight_cache_release(&cache);
  return true;
}

/**
 * Agree on setup success before ranks enter communicator-dependent construction.
 *
 * @param comm Parent communicator, already supplied by the caller.
 * @param local_ok Whether this rank completed the setup check.
 * @return True only when all ranks succeeded.
 */
static bool
multib_setup_agrees(struct gkyl_comm *comm, bool local_ok)
{
  int64_t failed = !local_ok, any_failed;
  gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  return !any_failed;
}

// Cheap material-domain rejection before allocating/writing any block. The
// actual corner/interior/face passes also enforce the material boundary.
static bool
gyrokinetic_multib_material_preflight(const struct gkyl_gyrokinetic_multib *inp)
{
  struct multib_preflight_cache cache = {0};
  const struct gkyl_gk_block_geom *bg = inp->gk_block_geom;
  const bool verbose = gkyl_gk_block_geom_is_verbose(bg);
  const int ndim = gkyl_gk_block_geom_ndim(bg);
  for (int b = 0; b < gkyl_gk_block_geom_num_blocks(bg); ++b) {
    const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(bg, b);
    if (bi->geometry.geometry_id != GKYL_GEOMETRY_TOKAMAK) {
      continue;
    }
    const struct gkyl_tok_geo_grid_inp *ti = &bi->geometry.tok_grid_info;
    struct gkyl_tok_geo *geo = multib_preflight_geo(&cache, &bi->geometry.efit_info, ti);
    if (!geo) {
      multib_preflight_cache_release(&cache);
      return false;
    }
    enum gkyl_tok_wall_policy policy = gkyl_tok_wall_policy_for(ti, geo->efit);
    bool ok = policy == GKYL_TOK_WALL_ENFORCE || policy == GKYL_TOK_WALL_NOT_ENFORCED;
    if (!ok) {
      fprintf(
        stderr, "TOK_GEO_WALL_UNAVAILABLE block=%d limiter_status=%d vertices=%d reason=%s\n", b,
        geo->efit->limiter_status, geo->efit->limiter_n, gkyl_tok_wall_policy_reason(policy)
      );
    }
    // A block that did not ask for containment builds without it.
    if (verbose && policy == GKYL_TOK_WALL_NOT_ENFORCED) {
      fprintf(
        stdout, "TOK_GEO_WALL_NOT_ENFORCED block=%d limiter_status=%d vertices=%d reason=%s\n", b,
        geo->efit->limiter_status, geo->efit->limiter_n, gkyl_tok_wall_policy_reason(policy)
      );
    }
    // Includes both radial bounds, or the fixed world flux in 1x. This does not substitute for
    // checks at the actual mapped radial coordinates during construction.
    // Plate coverage is a material-target question, so it is only meaningful
    // where a wall is enforced.
    void *pmctx = 0;
    mc2nu_t pmap = tok_preflight_radial_map(bi, &pmctx);
    bool unresolved = tok_preflight_map_unresolved(bi);
    if (verbose && unresolved) {
      fprintf(
        stdout,
        "GKYL_MATERIAL_PREFLIGHT scope=advisory block=%d "
        "reason=position_map_not_resolved_yet id=%d\n",
        b, (int)bi->geometry.position_map_info.id
      );
    }
    // An advisory check cannot reject based on raw surfaces the resolved map
    // may never use. Actual mapped geometry still enforces plate/wall limits.
    const int last_sample = ndim == 1 ? 0 : 32;
    for (int i = 0; i <= last_sample && ok && !unresolved && policy == GKYL_TOK_WALL_ENFORCE; ++i) {
      // As in production dimensional augmentation, coordinate 0 is theta in 1x.
      double psi = ndim == 1 ? bi->geometry.world[0] :
                               bi->lower[0] + (bi->upper[0] - bi->lower[0]) * i / 32.0;
      if (pmap) {
        double computational_psi = psi;
        pmap(0.0, &computational_psi, &psi, pmctx);
      }
      ok = gkyl_tok_geo_check_plate_coverage(geo, ti, psi);
    }
    gkyl_tok_geo_release(geo);
    if (!ok) {
      fprintf(stderr, "GKYL_MATERIAL_PREFLIGHT status=FAIL block=%d\n", b);
      multib_preflight_cache_release(&cache);
      return false;
    }
  }
  if (verbose) {
    fprintf(stdout, "GKYL_MATERIAL_PREFLIGHT status=PASS\n");
  }
  multib_preflight_cache_release(&cache);
  return true;
}

struct rho_wall_bound {
  int family, edge, group, steps;
  // Two-phase search: approach on the coarse lattice, then rewind one coarse
  // step and polish on the fine one. `polished` makes the rewind happen at
  // most once per group, so a group cannot oscillate between phases.
  int coarse, fine;
  bool polishing, polished;
  // Per group, this iteration: every rejected trial failed only on the
  // movable side of its block (tok_wall_trial_only_movable_side).
  bool reject_on_movable_side;
  double requested, requested_psi, other, axis, sep;
};

// Within one fine step of the boundary the region may not cross -- the
// adjuster's own resolution. The floor of the 2026-09-30 rule; shared by
// both places that refuse a region for reaching it.
static bool
rho_wall_at_floor(const struct rho_wall_bound *bd, double rho)
{
  const double stop = bd->family == 1 ? fmax(1.0, bd->other) : fmin(1.0, bd->other);
  return fabs(rho - stop) <= GKYL_RHO_WALL_STEP * (1.0 + 1e-9);
}

static bool
rho_wall_isfinite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof bits);
  return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

static bool
rho_wall_same(double a, double b)
{
  return rho_wall_isfinite(a) && rho_wall_isfinite(b) &&
         fabs(a - b) <= 128.0 * DBL_EPSILON * fmax(1.0, fmax(fabs(a), fabs(b)));
}

static int
rho_wall_group(struct rho_wall_bound *bounds, int b)
{
  while (bounds[b].group != b) {
    b = bounds[b].group;
  }
  return b;
}

// Return an owned effective declaration. Every trial uses the actual mapper,
// fresh compression/map state and the requested cell counts. Trials have no
// output and are always released. Only the subsequent ordinary constructor
// can expose a geometry; its wall checks are never in collection mode.
static struct gkyl_gk_block_geom *
gyrokinetic_multib_adjust_wall(const struct gkyl_gyrokinetic_multib *inp)
{
  const int n = gkyl_gk_block_geom_num_blocks(inp->gk_block_geom);
  const bool verbose = gkyl_gk_block_geom_is_verbose(inp->gk_block_geom);
  const int ndim = gkyl_gk_block_geom_ndim(inp->gk_block_geom);
  // Every allocation below is sized by n, and n reaches memset() as
  // n*sizeof(*p). Nothing here bounded n, so the compiler had to assume a
  // negative value was reachable and warned that the length could wrap
  // (-Wstringop-overflow at the two memsets in the iteration loop). State the
  // invariant once, before anything is allocated, rather than silencing it.
  if (n <= 0 || ndim <= 0) {
    fprintf(
      stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=empty_block_geometry blocks=%d ndim=%d\n", n, ndim
    );
    return 0;
  }
  struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(ndim, n);
  struct rho_wall_bound *bounds = gkyl_calloc(n, sizeof(*bounds));
  bool *failed = gkyl_calloc(n, sizeof(*failed));
  bool *bad_block = gkyl_calloc(n, sizeof(*bad_block));
  int *order = gkyl_malloc(n * sizeof(*order));
  for (int b = 0; b < n; ++b) {
    order[b] = b;
  }
  struct gkyl_gyrokinetic_multib *probe_inp = gkyl_malloc(sizeof(*probe_inp));
  *probe_inp = *inp;
  probe_inp->gk_block_geom = bg;
  probe_inp->use_gpu = false;
  struct gkyl_gyrokinetic_multib_app *probe = gkyl_calloc(1, sizeof(*probe));
  probe->gk_block_geom = bg;
  probe->block_comms = gkyl_calloc(n, sizeof(*probe->block_comms));
  struct gkyl_comm *serial = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = false});
  bool ok = false;

  // Initial opt-in scope: p1, serial application, identity or fresh built-in
  // X-point compression. Other modes need their own trial/transfer contract.
  int ranks = 0;
  gkyl_comm_get_size(inp->comm, &ranks);
  if (ranks != 1 || inp->poly_order != 1 || ndim < 2 || ndim > 3) {
    fprintf(
      stderr,
      "TOK_RHO_WALL_ADJUST_FAILED reason=unsupported_configuration ranks=%d poly_order=%d ndim=%d\n",
      ranks, inp->poly_order, ndim
    );
    goto cleanup;
  }

  for (int b = 0; b < n; ++b) {
    const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(inp->gk_block_geom, b);
    gkyl_gk_block_geom_set_block(bg, b, bi);
    bounds[b].group = b;
    probe->block_comms[b] = serial;
    if (bi->geometry.geometry_id != GKYL_GEOMETRY_TOKAMAK) {
      continue;
    }
    const struct gkyl_position_map_inp *pm = &bi->geometry.position_map_info;
    if ((pm->id != GKYL_PMAP_USER_INPUT && pm->id != GKYL_PMAP_XPT_COMPRESSION) || pm->maps[0] ||
        pm->maps[1] || pm->maps[2]) {
      fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=unsupported_position_map block=%d\n", b);
      goto cleanup;
    }
    struct gkyl_tok_geo *geo =
      gkyl_tok_geo_new(&bi->geometry.efit_info, &bi->geometry.tok_grid_info);
    double axis = geo->efit->simag, sep = geo->psisep;
    // Adjustment moves a bound so the domain fits inside the wall, so it is
    // only meaningful where a wall exists. Same predicate as everywhere else.
    bool wall_ok = gkyl_tok_wall_usable(geo->efit);
    gkyl_tok_geo_release(geo);
    if (!wall_ok || !rho_wall_isfinite(axis) || !rho_wall_isfinite(sep) || axis == sep) {
      fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=wall_or_flux_unavailable block=%d\n", b);
      goto cleanup;
    }
    bounds[b].axis = axis;
    bounds[b].sep = sep;
    const int family = gkyl_rho_wall_family(bi->geometry.tok_grid_info.ftype);
    if (!family) {
      continue; // Core and other types are checked but never moved.
    }
    double r2lo = (bi->lower[0] - axis) / (sep - axis), r2hi = (bi->upper[0] - axis) / (sep - axis);
    if (!rho_wall_isfinite(r2lo) || !rho_wall_isfinite(r2hi) || r2lo < 0 || r2hi < 0) {
      fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=invalid_rho block=%d\n", b);
      goto cleanup;
    }
    double rlo = sqrt(r2lo), rhi = sqrt(r2hi);
    int edge = family == 1 ? (rhi > rlo) : (rhi < rlo);
    // Only move a physical radial boundary; never move a declared radial join.
    if (bi->connections[0][edge].edge != GKYL_PHYSICAL) {
      continue;
    }
    bounds[b].family = family;
    bounds[b].edge = edge;
    bounds[b].requested = edge ? rhi : rlo;
    bounds[b].requested_psi = edge ? bi->upper[0] : bi->lower[0];
    bounds[b].other = edge ? rlo : rhi;
  }

  // Same-family theta/alpha neighbors own the same outer boundary. Keep
  // unrelated PF/core contours distinct even when their numeric flux agrees.
  for (int b = 0; b < n; ++b) {
    const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(bg, b);
    if (!bounds[b].family) {
      continue;
    }
    for (int d = 1; d < ndim; ++d) {
      for (int e = 0; e < 2; ++e) {
        const struct gkyl_target_edge *te = &bi->connections[d][e];
        if (te->edge == GKYL_PHYSICAL || te->bid == b) {
          continue;
        }
        int j = te->bid;
        const struct gkyl_gk_block_geom_info *bj = gkyl_gk_block_geom_get_block(bg, j);
        if (bj->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK &&
            gkyl_rho_wall_family(bj->geometry.tok_grid_info.ftype) == bounds[b].family &&
            !bounds[j].family) {
          fprintf(
            stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=mixed_boundary_ownership block=%d peer=%d\n",
            b, j
          );
          goto cleanup;
        }
        if (bounds[b].family != bounds[j].family) {
          continue;
        }
        const struct gkyl_efit_inp *a = &bi->geometry.efit_info, *c = &bj->geometry.efit_info;
        if (!rho_wall_same(bounds[b].requested, bounds[j].requested) ||
            !rho_wall_same(bounds[b].other, bounds[j].other) ||
            !rho_wall_same(bounds[b].axis, bounds[j].axis) ||
            !rho_wall_same(bounds[b].sep, bounds[j].sep) || strcmp(a->filepath, c->filepath) ||
            a->reflect != c->reflect || a->rz_poly_order != c->rz_poly_order ||
            a->flux_poly_order != c->flux_poly_order ||
            bi->geometry.tok_grid_info.use_cubics != bj->geometry.tok_grid_info.use_cubics) {
          fprintf(
            stderr,
            "TOK_RHO_WALL_ADJUST_FAILED reason=incompatible_boundary_group block=%d peer=%d\n", b, j
          );
          goto cleanup;
        }
        int rb = rho_wall_group(bounds, b), rj = rho_wall_group(bounds, j);
        if (rb != rj) {
          bounds[rj].group = rb;
        }
      }
    }
  }
  for (int b = 0; b < n; ++b) {
    bounds[b].group = rho_wall_group(bounds, b);
  }

  for (int iteration = 0; iteration <= 10000; ++iteration) {
    memset(failed, 0, n * sizeof(*failed));
    memset(bad_block, 0, n * sizeof(*bad_block));
    bool any = false;
    // An explicitly supplied wall target can lose its far-bound root because
    // the requested contour exits elsewhere on the wall (ASDEX wide PF).
    // Permit the same inward rho search before constructing that contour.
    // Original plate failures and fixed-bound target failures still reject.
    for (int b = 0; b < n; ++b) {
      const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(bg, b);
      if (bi->geometry.geometry_id != GKYL_GEOMETRY_TOKAMAK) {
        continue;
      }
      const struct gkyl_tok_geo_grid_inp *ti = &bi->geometry.tok_grid_info;
      struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&bi->geometry.efit_info, ti);
      double fixed = bounds[b].edge ? bi->lower[0] : bi->upper[0];
      if (tok_plate_coverage_status(geo, ti, fixed)) {
        gkyl_tok_geo_release(geo);
        fprintf(
          stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=fixed_boundary_target_unavailable block=%d\n",
          b
        );
        goto cleanup;
      }
      bool fatal = false;
      void *pmctx = 0;
      mc2nu_t pmap = tok_preflight_radial_map(bi, &pmctx);
      for (int j = 0; j <= 32; ++j) {
        double psi = bi->lower[0] + (bi->upper[0] - bi->lower[0]) * j / 32.0;
        if (pmap) {
          double computational_psi = psi;
          pmap(0.0, &computational_psi, &psi, pmctx);
        }
        int status = tok_plate_coverage_status(geo, ti, psi);
        if (!status) {
          continue;
        }
        if (status != 1 || !bounds[b].family) {
          fatal = true;
          break;
        }
        bounds[bounds[b].group].reject_on_movable_side = false;
        failed[bounds[b].group] = true;
        bad_block[b] = true;
        any = true;
        if (verbose) {
          fprintf(
            stdout,
            "TOK_RHO_WALL_TARGET_RETRY block=%d family=%s psi=%.17g reason=explicit_target_root_unavailable\n",
            b, bounds[b].family == 1 ? "SOL" : "PF", psi
          );
        }
        // Other active endpoints/fluxes are checked on the next candidate;
        // no geometry is constructed while any target lacks coverage.
        break;
      }
      gkyl_tok_geo_release(geo);
      if (fatal) {
        fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=original_plate_coverage block=%d\n", b);
        goto cleanup;
      }
    }
    if (any) {
      goto advance_wall_bounds;
    }
    for (int k = 0; k < n; ++k) {
      int b = order[k];
      // Once a group fails, this candidate cannot be selected. Probe its
      // previous offender first next time, and defer the other members and
      // unchanged core until a candidate can actually pass. Iteration zero
      // visits the original ordering and captures every requested contour.
      if (iteration > 0 && (failed[bounds[b].group] || (any && !bounds[b].family))) {
        continue;
      }
      struct gkyl_gk_block_geom_info bi = *gkyl_gk_block_geom_get_block(bg, b);
      if (bi.geometry.geometry_id != GKYL_GEOMETRY_TOKAMAK) {
        continue;
      }
      for (int d = 0; d < ndim; ++d) {
        bi.cuts[d] = 1;
      }
      // Keep radial candidates inexpensive by deferring X-point cut optimization to
      // the production rebuild. Complete plain maps supply containment evidence;
      // refused row correspondence cannot certify a bound. Final geometry must
      // still pass the production wall and metric guards with the requested map.
      bi.geometry.tok_grid_info.relaxed_xptcut_optimize = false;
      bi.geometry.tok_grid_info.relaxed_xptcut_trial_status = 0;
      if (verbose) {
        fprintf(stdout, "TOK_RHO_WALL_TRIAL iteration=%d block=%d\n", iteration, b);
      }
      struct tok_wall_trial trial = {0};
      tok_wall_trial_begin(&trial, bounds[b].family ? bounds[b].edge : -1);
      if (iteration == 0 && bounds[b].family) {
        tok_wall_trial_capture_requested(&trial, b, bounds[b].requested);
      }
      struct gkyl_gyrokinetic_app *app =
        gyrokinetic_multib_app_new_geom_from_block(probe_inp, b, probe, &bi, false, &trial);
      long violations = tok_wall_trial_end(&trial);
      bool fixed_violation = tok_wall_trial_has_fixed_violation(&trial);
      bool fixed_node_outside = tok_wall_trial_has_fixed_node_outside(&trial);
      bool plate_invalid = tok_wall_trial_plate_invalid(&trial);
      bool rule_refused = tok_wall_trial_row_rule_refused(&trial);
      bool jac_invalid = tok_wall_trial_jacobian_invalid(&trial);
      gkyl_gyrokinetic_app_release_geom(app);
      // A refused row never completed the map's containment checks. It cannot
      // certify a candidate, even if it happened to record no outside points.
      if (rule_refused) {
        fprintf(
          stderr,
          "TOK_RHO_WALL_ADJUST_FAILED reason=trial_containment_incomplete iteration=%d block=%d\n",
          iteration, b
        );
        goto cleanup;
      }
      // All corner/interior/surface maps were checked before metrics. A plain
      // trial's determinant can fail where the final X-point cut-optimized map succeeds;
      // retain that diagnostic, and rebuild with hard guards before exposing it.
      if (jac_invalid && verbose) {
        fprintf(
          stdout,
          "TOK_RHO_WALL_TRIAL_CONSTRUCTION_NOTE iteration=%d block=%d jacobian_invalid=1 diagnostic_only=1\n",
          iteration, b
        );
      }
      if (violations) {
        if (verbose) {
          fprintf(
            stdout, "TOK_RHO_WALL_TRIAL_REJECTED iteration=%d block=%d wall_checks_failed=%ld\n",
            iteration, b, violations
          );
        }
        if (plate_invalid) {
          // A plate the driver declared is not finite (TOK_GEO_WALL_PLATE_INVALID).
          // The declaration is wrong; no boundary the adjuster moves changes it.
          fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=declared_plate_invalid block=%d\n", b);
          goto cleanup;
        }
        if (fixed_node_outside) {
          // Shrinking the opposite edge cannot move this outside node. The
          // fixed edge may be the separatrix or another declared flux surface;
          // preserve that distinction in the diagnostic.
          double fixed_psi = bounds[b].edge ? bi.lower[0] : bi.upper[0];
          const char *reason = bounds[b].family && rho_wall_same(fixed_psi, bounds[b].sep) ?
                                 "separatrix_outside_vessel" :
                                 "fixed_boundary_outside_vessel";
          fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=%s block=%d\n", reason, b);
          goto cleanup;
        }
        if (fixed_violation) {
          fprintf(
            stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=fixed_boundary_wall_violation block=%d\n", b
          );
          goto cleanup;
        }
        if (!bounds[b].family) {
          fprintf(
            stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=unadjustable_wall_violation block=%d\n", b
          );
          goto cleanup;
        }
        int g = bounds[b].group;
        bool on_side = tok_wall_trial_only_movable_side(&trial);
        bounds[g].reject_on_movable_side = failed[g] ? bounds[g].reject_on_movable_side && on_side :
                                                       on_side;
        failed[g] = true;
        bad_block[b] = true;
        any = true;
      }
    }
    // Refine the last coarse interval before selecting a bound. This avoids
    // coarse-step overshoot for a monotone acceptance transition; arbitrary
    // discrete grids need not be monotone. The geometry regressions compare
    // this accelerator with exhaustive fine stepping for SOL and PF cases.
    bool owed_polish = false;
    if (!any) {
      for (int g = 0; g < n; ++g) {
        if (failed[g] || bounds[g].polished || bounds[g].coarse < 1) {
          continue;
        }
        bounds[g].coarse -= 1;
        bounds[g].fine = 1;
        bounds[g].polishing = true;
        bounds[g].polished = true;
        owed_polish = true;
        if (verbose) {
          fprintf(
            stdout,
            "TOK_RHO_WALL_POLISH group=%d bracket_coarse=%d; "
            "re-approaching at the fine step\n",
            g, bounds[g].coarse + 1
          );
        }
      }
    }
    if (owed_polish) {
      for (int b = 0; b < n; ++b) {
        int g = bounds[b].group;
        if (!bounds[g].polishing) {
          continue;
        }
        double rho, psi;
        if (!gkyl_rho_wall_next_phased(
              bounds[g].requested, bounds[g].other, bounds[g].axis, bounds[g].sep, bounds[g].family,
              bounds[g].coarse, bounds[g].fine, &rho, &psi
            )) {
          fprintf(
            stderr,
            "TOK_RHO_WALL_ADJUST_FAILED reason=no_admissible_increment "
            "group=%d requested_rho=%.17g coarse=%d fine=%d\n",
            g, bounds[g].requested, bounds[g].coarse, bounds[g].fine
          );
          goto cleanup;
        }
        struct gkyl_gk_block_geom_info bi = *gkyl_gk_block_geom_get_block(bg, b);
        if (bounds[b].edge) {
          bi.upper[0] = psi;
        } else {
          bi.lower[0] = psi;
        }
        gkyl_gk_block_geom_set_block(bg, b, &bi);
      }
      continue;
    }
    if (!any) {
      for (int b = 0; b < n; ++b) {
        if (bounds[b].family) {
          const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(bg, b);
          double psi = bounds[b].edge ? bi->upper[0] : bi->lower[0];
          double rho = sqrt((psi - bounds[b].axis) / (bounds[b].sep - bounds[b].axis));
          if (verbose) {
            fprintf(
              stdout,
              "TOK_RHO_WALL_BOUND block=%d family=%s edge=%d requested_rho=%.17g effective_rho=%.17g requested_psi=%.17g effective_psi=%.17g steps=%d\n",
              b, bounds[b].family == 1 ? "SOL" : "PF", bounds[b].edge, bounds[b].requested, rho,
              bounds[b].requested_psi, psi, bounds[bounds[b].group].steps
            );
          }
          // A region the wall pushed all the way down to the adjuster's own
          // resolution -- one fine step from the boundary it may not cross -- is
          // not a region the grid can represent (user decision 2026-09-30):
          // measured, the rows of such a layer (0.06 mm at the inboard midplane)
          // cross each other within the node accuracy. The separatrix sits
          // narrowly inside the wall, which the user put out of scope, so this
          // refuses with its own reason and the harness records an exclusion.
          // The floor is the step the search itself takes; no new number.
          if (bounds[bounds[b].group].steps > 0) {
            const double stop = bounds[b].family == 1 ? fmax(1.0, bounds[b].other) :
                                                        fmin(1.0, bounds[b].other);
            if (rho_wall_at_floor(&bounds[b], rho)) {
              fprintf(
                stderr,
                "TOK_RHO_WALL_ADJUST_FAILED reason=region_shrunk_to_adjuster_floor block=%d family=%s effective_rho=%.17g stop_rho=%.17g step_rho=%g\n",
                b, bounds[b].family == 1 ? "SOL" : "PF", rho, stop, GKYL_RHO_WALL_STEP
              );
              goto cleanup;
            }
          }
        }
      }
      if (verbose) {
        fprintf(
          stdout,
          "TOK_RHO_WALL_ADJUST_SELECTED iterations=%d step_rho=%g; rebuilding with hard wall guards\n",
          iteration, GKYL_RHO_WALL_STEP
        );
      }
      ok = true;
      break;
    }
advance_wall_bounds:
    if (iteration == 10000) {
      break;
    }
    int next = 0;
    for (int b = 0; b < n; ++b) {
      if (bad_block[b]) {
        order[next++] = b;
      }
    }
    for (int b = 0; b < n; ++b) {
      if (!bad_block[b] && bounds[b].family) {
        order[next++] = b;
      }
    }
    for (int b = 0; b < n; ++b) {
      if (!bounds[b].family) {
        order[next++] = b;
      }
    }
    for (int g = 0; g < n; ++g) {
      if (failed[g]) {
        ++bounds[g].steps;
        if (bounds[g].polishing) {
          ++bounds[g].fine;
        } else {
          ++bounds[g].coarse;
        }
      }
    }
    for (int b = 0; b < n; ++b) {
      int g = bounds[b].group;
      if (!failed[g]) {
        continue;
      }
      double rho, psi;
      if (!gkyl_rho_wall_next_phased(
            bounds[g].requested, bounds[g].other, bounds[g].axis, bounds[g].sep, bounds[g].family,
            bounds[g].coarse, bounds[g].fine, &rho, &psi
          )) {
        // The COARSE lattice can run out of room before the fine one does.
        // A request that starts close to its stop bound -- NSTX-U 202800 asks
        // for SOL rho 1.005, only 0.005 above the separatrix -- gets four
        // usable coarse steps, and the fifth would cross the bound. Giving up
        // there discards up to nine admissible FINE points inside a gap no
        // coarse step can land in, and it turned a passing shot into a failure.
        // So drop to the fine lattice from the last valid coarse position and
        // only report exhaustion if that fails too.
        bool fell_back = false;
        if (!bounds[g].polishing && bounds[g].coarse > 0) {
          bounds[g].coarse -= 1;
          bounds[g].fine = 1;
          bounds[g].polishing = true;
          bounds[g].polished = true;
          if (verbose) {
            fprintf(
              stdout,
              "TOK_RHO_WALL_COARSE_EXHAUSTED group=%d at_coarse=%d; "
              "falling back to the fine step\n",
              g, bounds[g].coarse + 1
            );
          }
          fell_back = gkyl_rho_wall_next_phased(
            bounds[g].requested, bounds[g].other, bounds[g].axis, bounds[g].sep, bounds[g].family,
            bounds[g].coarse, bounds[g].fine, &rho, &psi
          );
        }
        if (!fell_back) {
          // The lattice ran out after a rejected trial. If that trial sat at the
          // floor and failed only on the side of the edge being shrunk, the
          // wall cuts within one adjuster step of the separatrix: the same
          // out-of-scope case the floor rule refuses, one step worse -- the
          // floor bound itself does not fit (NSTX-U 203532 under the C1 psi:
          // 0.89 of a step between separatrix and wall). User decision
          // 2026-10-03. Any other exhaustion is still a hard failure.
          const struct gkyl_gk_block_geom_info *cur = gkyl_gk_block_geom_get_block(bg, b);
          const double tried = bounds[b].edge ? cur->upper[0] : cur->lower[0];
          const double rho_tried =
            sqrt((tried - bounds[b].axis) / (bounds[b].sep - bounds[b].axis));
          if (bounds[g].reject_on_movable_side && rho_wall_at_floor(&bounds[b], rho_tried)) {
            const double stop = bounds[b].family == 1 ? fmax(1.0, bounds[b].other) :
                                                        fmin(1.0, bounds[b].other);
            fprintf(
              stderr,
              "TOK_RHO_WALL_ADJUST_FAILED reason=region_shrunk_to_adjuster_floor block=%d family=%s effective_rho=%.17g stop_rho=%.17g step_rho=%g floor_trial=rejected_on_movable_side\n",
              b, bounds[b].family == 1 ? "SOL" : "PF", rho_tried, stop, GKYL_RHO_WALL_STEP
            );
            goto cleanup;
          }
          fprintf(
            stderr,
            "TOK_RHO_WALL_ADJUST_FAILED reason=no_admissible_increment group=%d requested_rho=%.17g coarse=%d fine=%d\n",
            g, bounds[g].requested, bounds[g].coarse, bounds[g].fine
          );
          goto cleanup;
        }
      }
      struct gkyl_gk_block_geom_info bi = *gkyl_gk_block_geom_get_block(bg, b);
      if (bounds[b].edge) {
        bi.upper[0] = psi;
      } else {
        bi.lower[0] = psi;
      }
      gkyl_gk_block_geom_set_block(bg, b, &bi);
      if (verbose) {
        fprintf(
          stdout,
          "TOK_RHO_WALL_ADJUST_STEP block=%d family=%s step=%d phase=%s coarse=%d fine=%d rho=%.17g psi=%.17g\n",
          b, bounds[b].family == 1 ? "SOL" : "PF", bounds[g].steps,
          bounds[g].polishing ? "fine" : "coarse", bounds[g].coarse, bounds[g].fine, rho, psi
        );
      }
    }
  }

cleanup:
  gkyl_comm_release(serial);
  gkyl_free(probe->block_comms);
  gkyl_free(probe);
  gkyl_free(probe_inp);
  gkyl_free(bounds);
  gkyl_free(failed);
  gkyl_free(bad_block);
  gkyl_free(order);
  if (!ok) {
    gkyl_gk_block_geom_release(bg);
    return 0;
  }
  return bg;
}

/**
 * Exchange parallel endpoint phases and deflate donor-minus-local twist shifts.
 * Raw geometry is read-only; shifted send ranges select upper faces directly,
 * including when a rank has just one parallel cell.
 *
 * @param mbapp Multiblock app with geometry, face connections and shift storage initialized.
 */
void
gyrokinetic_multib_calc_ts_shift(struct gkyl_gyrokinetic_multib_app *mbapp)
{
  int par_dir = mbapp->block_topo->ndim - 1;
  int nlocal = mbapp->num_local_blocks;
  // A rank with no blocks must still participate in the global transfer.
  int capacity = GKYL_MAX2(nlocal, 1);
  struct gkyl_array *raw[capacity], *received[capacity];
  struct gkyl_multib_comm_conn *send[capacity];

  for (int b = 0; b < nlocal; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
    raw[b] = sbapp->gk_geom->geo_surf[par_dir].deltats;
    received[b] = gkyl_array_clone(raw[b]);
    struct gkyl_multib_comm_conn *conn = mbapp->mbcc_sync_conf->send[b];
    send[b] = gkyl_multib_comm_conn_new(conn->num_comm_conn, conn->comm_conn);

    // Surface arrays store a cell's lower face at its own index and its
    // upper face at the next index. Do not overwrite the lower-face value.
    for (int n = 0; n < send[b]->num_comm_conn; ++n) {
      struct gkyl_comm_conn *entry = &send[b]->comm_conn[n];
      if (entry->src_dir == par_dir && entry->src_edge == GKYL_UPPER_POSITIVE) {
        int lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
        for (int d = 0; d < sbapp->cdim; ++d) {
          lower[d] = entry->range.lower[d] + (d == par_dir);
          upper[d] = entry->range.upper[d] + (d == par_dir);
        }
        gkyl_sub_range_init(&entry->range, &sbapp->local_ext, lower, upper);
      }
    }
  }
  gkyl_multib_comm_conn_array_transfer(
    mbapp->comm, nlocal, mbapp->local_blocks, send, mbapp->mbcc_sync_conf->recv, raw, received
  );

  for (int b = 0; b < nlocal; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
    struct gkyl_array *buffer = mkarr(sbapp->use_gpu, raw[b]->ncomp, raw[b]->size);

    // Store both jumps in distinct ghost planes, even for a one-cell rank.
    gkyl_array_copy_range_to_range(
      buffer, raw[b], &sbapp->local_lower_ghost[par_dir], &sbapp->local_lower_skin[par_dir]
    );
    gkyl_array_accumulate_range(received[b], -1.0, buffer, &sbapp->local_lower_ghost[par_dir]);
    gkyl_array_accumulate_range(received[b], -1.0, raw[b], &sbapp->local_upper_ghost[par_dir]);
    gkyl_array_release(buffer);

    // Explicit shift functions keep their projected values.
    if (!sbapp->core_parallel_bcs.lower_shift_func) {
      const struct gkyl_range *lower = sbapp->gk_geom->has_LCFS ?
                                         &sbapp->local_lower_ghost_par_core :
                                         &sbapp->local_lower_ghost[par_dir];
      const struct gkyl_range *upper = sbapp->gk_geom->has_LCFS ?
                                         &sbapp->local_upper_ghost_par_core :
                                         &sbapp->local_upper_ghost[par_dir];
      gyrokinetic_deflate_delta_ts(sbapp, received[b], lower, upper);
    }
    gkyl_multib_comm_conn_release(send[b]);
    gkyl_array_release(received[b]);
  }
}

static gkyl_gyrokinetic_multib_app *
gyrokinetic_multib_app_new_geom_impl(const struct gkyl_gyrokinetic_multib *);
static gkyl_gyrokinetic_multib_app *gyrokinetic_multib_app_new_impl(const struct gkyl_gyrokinetic_multib
                                                                      *);

static gkyl_gyrokinetic_multib_app *
gyrokinetic_multib_app_wall_wrapper(const struct gkyl_gyrokinetic_multib *inp, bool geometry_only)
{
  // Off unless the input asks for it. Adjustment judges each trial domain by
  // the containment tests, so a block that does not enforce the wall would let
  // every trial pass and the requested bounds would be kept silently.
  const bool adjust_wall = inp && inp->adjust_if_exceeding_wall;
  if (adjust_wall) {
    const struct gkyl_gk_block_geom *bg = inp->gk_block_geom;
    for (int b = 0; b < gkyl_gk_block_geom_num_blocks(bg); ++b) {
      const struct gkyl_gk_block_geom_info *bi = gkyl_gk_block_geom_get_block(bg, b);
      if (gkyl_gk_block_geom_ndim(bg) > 1 &&
          (!rho_wall_isfinite(bi->lower[0]) || !rho_wall_isfinite(bi->upper[0]) ||
           !(bi->upper[0] > bi->lower[0]))) {
        fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=invalid_radial_bounds block=%d\n", b);
        return 0;
      }
      if (bi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK &&
          !bi->geometry.tok_grid_info.enforce_wall) {
        fprintf(stderr, "TOK_RHO_WALL_ADJUST_FAILED reason=wall_not_enforced block=%d\n", b);
        return 0;
      }
    }
  }
  if (!adjust_wall) {
    return geometry_only ? gyrokinetic_multib_app_new_geom_impl(inp) :
                           gyrokinetic_multib_app_new_impl(inp);
  }
  if (!gkyl_gyrokinetic_multib_app_geometry_preflight(inp)) {
    return 0;
  }
  if (!multib_setup_agrees(inp->comm, gyrokinetic_multib_opoint_preflight(inp))) {
    return 0;
  }
  struct gkyl_gk_block_geom *bg = gyrokinetic_multib_adjust_wall(inp);
  if (!multib_setup_agrees(inp->comm, bg != NULL)) {
    if (bg) {
      gkyl_gk_block_geom_release(bg);
    }
    return 0;
  }
  struct gkyl_gyrokinetic_multib *effective = gkyl_malloc(sizeof(*effective));
  *effective = *inp;
  effective->gk_block_geom = bg;
  gkyl_gyrokinetic_multib_app *app = geometry_only ?
                                       gyrokinetic_multib_app_new_geom_impl(effective) :
                                       gyrokinetic_multib_app_new_impl(effective);
  gkyl_free(effective);
  gkyl_gk_block_geom_release(bg);
  return app;
}

// Both public construction paths pass the same validated metadata to child blocks.
static void
multib_init_io(
  const struct gkyl_gyrokinetic_multib *mbinp, struct gkyl_gyrokinetic_multib_app *mbapp
)
{
  // Create multiblock metadata to pass to each block, and combine with user's metadata.
  const char *fmt_btopo = "%s-block_topo.gkyl";
  int sz = gkyl_calc_strlen(fmt_btopo, mbapp->name);
  char fileNm_btopo[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm_btopo, sizeof fileNm_btopo, fmt_btopo, mbapp->name);

  // Basic metadata for I/O (including metadata optional from user).
  const char *build_id = GIT_COMMIT_ID;
  const char *build_date = GKYL_BUILD_DATE;
  struct gkyl_msgpack_map_elem io_meta_default[] = {
    {.key = "changeset", .elem_type = GKYL_MP_STRING, .cval = (char *)build_id},
    {.key = "builddate", .elem_type = GKYL_MP_STRING, .cval = (char *)build_date},
    {.key = "is_multib", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 1},
    {.key = "topo_file", .elem_type = GKYL_MP_STRING, .cval = fileNm_btopo},
  };
  mbapp->io_meta_basic = gyrokinetic_app_input_metadata(
    sizeof(io_meta_default) / sizeof(io_meta_default[0]), io_meta_default, &mbinp->metadata,
    &mbapp->io_meta_basic_len
  );
}

gkyl_gyrokinetic_multib_app *
gkyl_gyrokinetic_multib_app_new_geom(const struct gkyl_gyrokinetic_multib *inp)
{
  return gyrokinetic_multib_app_wall_wrapper(inp, true);
}

gkyl_gyrokinetic_multib_app *
gkyl_gyrokinetic_multib_app_new(const struct gkyl_gyrokinetic_multib *inp)
{
  return gyrokinetic_multib_app_wall_wrapper(inp, false);
}

static gkyl_gyrokinetic_multib_app *
gyrokinetic_multib_app_new_geom_impl(const struct gkyl_gyrokinetic_multib *mbinp)
{
  // Reject invalid declarations before communicator access or app allocation.
  if (!gkyl_gyrokinetic_multib_app_geometry_preflight(mbinp)) {
    return 0;
  }
  if (!multib_setup_agrees(mbinp->comm, gyrokinetic_multib_opoint_preflight(mbinp))) {
    return 0;
  }
  if (!multib_setup_agrees(mbinp->comm, gyrokinetic_multib_material_preflight(mbinp))) {
    return 0;
  }

  int my_rank, num_ranks;
  gkyl_comm_get_rank(mbinp->comm, &my_rank);
  gkyl_comm_get_size(mbinp->comm, &num_ranks);

  int tot_max[2];
  calc_tot_and_max_cuts(mbinp->gk_block_geom, tot_max);
  if ((num_ranks > tot_max[0]) || (num_ranks < tot_max[1])) {
    fprintf(
      stderr, "\nSpecified %d total cuts but provided %d processes, \
and the maximum number of cuts in a block is %d\n\n",
      tot_max[0], num_ranks, tot_max[1]
    );
    return 0;
  }

  struct gkyl_gyrokinetic_multib_app *mbapp = gkyl_malloc(sizeof(*mbapp));
  mbapp->fdot_args = (struct gkyl_gyrokinetic_multib_fdot_args){0};

  strcpy(mbapp->name, mbinp->name);
  mbapp->comm = gkyl_comm_acquire(mbinp->comm);
  mbapp->use_gpu = mbinp->use_gpu;

  multib_init_io(mbinp, mbapp);

  multib_tok_orient_blocks(mbinp->gk_block_geom, mbapp);

  int cdim = gkyl_gk_block_geom_ndim(mbapp->gk_block_geom);
  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);

  // Construct round-robin decomposition.
  int *branks = gkyl_malloc(sizeof(int[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, i);
    branks[i] = calc_cuts(cdim, bgi->cuts);
  }
  mbapp->round_robin = gkyl_rrobin_decomp_new(num_ranks, num_blocks, branks);

  int num_local_blocks = 0;
  mbapp->local_blocks = gkyl_malloc(sizeof(int[num_blocks]));

  int lidx = 0;
  int *rank_list = gkyl_malloc(sizeof(int[num_ranks])); // This is larger than needed.

  mbapp->decomp = gkyl_malloc(num_blocks * sizeof(struct gkyl_rect_decomp *));

  // Construct list of block communicators: there are as many
  // communicators as blocks. Not all communicators are valid on each
  // rank. The total number of valid communicators is
  // num_local_blocks.
  mbapp->block_comms = gkyl_malloc(num_blocks * sizeof(struct gkyl_comm *));
  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rrobin_decomp_getranks(mbapp->round_robin, i, rank_list);

    bool is_my_rank_in_decomp = has_int(branks[i], my_rank, rank_list);

    if (is_my_rank_in_decomp) {
      mbapp->local_blocks[lidx++] = i;
      num_local_blocks += 1;
    }

    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, i);
    struct gkyl_range block_global_range;
    gkyl_create_global_range(cdim, bgi->cells, &block_global_range);

    mbapp->decomp[i] = gkyl_rect_decomp_new_from_cuts(cdim, bgi->cuts, &block_global_range);

    bool status;
    mbapp->block_comms[i] = gkyl_comm_create_comm_from_ranks(
      mbinp->comm, branks[i], rank_list, mbapp->decomp[i], &status
    );
  }

  mbapp->num_local_blocks = num_local_blocks;

  printf("Rank %d handles %d Apps\n", my_rank, num_local_blocks);
  for (int i = 0; i < num_local_blocks; ++i) {
    printf("  Rank %d handles block %d\n", my_rank, mbapp->local_blocks[i]);
  }

  mbapp->num_species = 0;
  mbapp->num_neut_species = 0;
  mbapp->update_field = 0;
  mbapp->singleb_apps = 0;

  if (num_local_blocks > 0) {
    mbapp->num_species = mbinp->num_species;
    mbapp->num_neut_species = mbinp->num_neut_species;
    mbapp->update_field =
      !mbinp->skip_field; // Note inversion of truth value (default: update field).

    mbapp->singleb_apps = gkyl_malloc(num_local_blocks * sizeof(struct gkyl_gyrokinetic_app *));
  }

  for (int i = 0; i < mbinp->num_species; ++i) {
    strcpy(mbapp->species_name[i], mbinp->species[i].name);
  }

  for (int i = 0; i < mbinp->num_neut_species; ++i) {
    strcpy(mbapp->neut_species_name[i], mbinp->neut_species[i].name);
  }

  // Write the block topo file.
  gkyl_gyrokinetic_multib_app_write_topo(mbapp);

  // Create single-block grids and geometries.
  for (int i = 0; i < num_local_blocks; ++i) {
    mbapp->singleb_apps[i] = singleb_app_new_geom(mbinp, mbapp->local_blocks[i], mbapp);
  }

  // Create connections needed for conf-space syncs.
  int ghost[] = {1, 1, 1};
  mbapp->mbcc_sync_conf = gkyl_malloc(sizeof(struct gkyl_mbcc_sr));
  mbapp->mbcc_sync_conf->send =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  mbapp->mbcc_sync_conf->recv =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));

  for (int bI = 0; bI < num_local_blocks; ++bI) {
    int bid = mbapp->local_blocks[bI];

    gkyl_rrobin_decomp_getranks(mbapp->round_robin, bid, rank_list);
    int brank = -1;
    for (int i = 0; i < branks[bid]; ++i) {
      if (rank_list[i] == my_rank) {
        brank = i;
      }
    }

    mbapp->mbcc_sync_conf->recv[bI] = gkyl_multib_comm_conn_new_recv(
      bid, brank, ghost, &mbapp->block_topo->conn[bid], mbapp->decomp
    );
    mbapp->mbcc_sync_conf->send[bI] = gkyl_multib_comm_conn_new_send(
      bid, brank, ghost, &mbapp->block_topo->conn[bid], mbapp->decomp
    );

    struct gkyl_multib_comm_conn *mbcc_s = mbapp->mbcc_sync_conf->send[bI],
                                 *mbcc_r = mbapp->mbcc_sync_conf->recv[bI];
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[bI];

    for (int ns = 0; ns < mbcc_s->num_comm_conn; ++ns) {
      struct gkyl_comm_conn *ccs = &mbcc_s->comm_conn[ns];
      int rankIdx = ccs->rank;
      gkyl_rrobin_decomp_getranks(mbapp->round_robin, ccs->block_id, rank_list);
      ccs->rank = rank_list[rankIdx];
      gkyl_sub_range_init(&ccs->range, &sbapp->local_ext, ccs->range.lower, ccs->range.upper);
    }
    for (int nr = 0; nr < mbcc_r->num_comm_conn; ++nr) {
      struct gkyl_comm_conn *ccr = &mbcc_r->comm_conn[nr];
      int rankIdx = ccr->rank;
      gkyl_rrobin_decomp_getranks(mbapp->round_robin, ccr->block_id, rank_list);
      ccr->rank = rank_list[rankIdx];
      gkyl_sub_range_init(&ccr->range, &sbapp->local_ext, ccr->range.lower, ccr->range.upper);
    }

    gkyl_multib_comm_conn_sort(mbcc_r);
    gkyl_multib_comm_conn_sort(mbcc_s);
  }

  gyrokinetic_xptcut_optimize(mbinp, mbapp);

  // NOTE on multiblock interface metric continuity: the raw per-block interior
  // geometry (geo_int.jacobgeo, g_ij, etc.) is never reconciled across a
  // z-direction block interface -- each block's DG geometry is constructed
  // independently, and gkyl_multib_comm_conn_array_transfer below only
  // ghost-copies (gkyl_array_copy_range_to_range in multib_comm_conn_*.c),
  // never averages or blends. Real, sometimes large (tens of percent)
  // discontinuities in the raw interior metric at a shared interface are
  // therefore expected, not a bug -- see
  // ixf-vs-main-comp/IXF_VS_MAIN_CHANGES.md section 6.2 and
  // ixf-vs-main-comp/check_interface_continuity.py for quantified bounds
  // (identical between this branch and main wherever neither side's block
  // uses straight_xpt_ray, confirming this is pre-existing architecture,
  // not something this branch introduced or changed).
  // The surface Jacobian ratio below supplies an interface correction:
  // the local Jacobian is divided by the synchronized donor Jacobian.
  // Raw phase offsets (deltats) remain unchanged; the full constructor
  // separately derives twist-shift jumps from the block endpoints. These
  // operations do not blend the independently constructed interior metrics.
  //
  // Sync the conf-space volume Jacobian needed for syncing quantities that include a
  // jacobgeo factor in them.
  struct gkyl_array *jacs_vol[mbapp->num_local_blocks];
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
    jacs_vol[b] = sbapp->gk_geom->geo_int.jacobgeo_ghost;
  }
  gkyl_multib_comm_conn_array_transfer(
    mbapp->comm, mbapp->num_local_blocks, mbapp->local_blocks, mbapp->mbcc_sync_conf->send,
    mbapp->mbcc_sync_conf->recv, jacs_vol, jacs_vol
  );

  // Sync the surface conf-space Jacobian, compute its reciprocal, and store its
  // product with the Jacobian of this block in the ghost cell.
  for (int d = 0; d < cdim; d++) {
    struct gkyl_array *jacs[mbapp->num_local_blocks];
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
      struct gk_geom_surf geo_surf = sbapp->gk_geom->geo_surf[d];
      jacs[b] = geo_surf.jacobgeo_ratio;
      gkyl_array_copy_range(jacs[b], geo_surf.jacobgeo, &sbapp->local_lower_skin[d]);
      gkyl_array_copy_range_to_range(
        jacs[b], geo_surf.jacobgeo, &sbapp->local_upper_skin[d], &sbapp->local_upper_ghost[d]
      );
    }
    gkyl_multib_comm_conn_array_transfer(
      mbapp->comm, mbapp->num_local_blocks, mbapp->local_blocks, mbapp->mbcc_sync_conf->send,
      mbapp->mbcc_sync_conf->recv, jacs, jacs
    );

    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
      struct gk_geom_surf geo_surf = sbapp->gk_geom->geo_surf[d];
      struct gkyl_array *jacgeo =
        mkarr(mbapp->use_gpu, geo_surf.jacobgeo_ratio->ncomp, geo_surf.jacobgeo_ratio->size);

      gkyl_array_set_range(jacgeo, 1.0, geo_surf.jacobgeo_ratio, &sbapp->local_lower_ghost[d]);
      gkyl_array_set_range(jacgeo, 1.0, geo_surf.jacobgeo_ratio, &sbapp->local_upper_ghost[d]);
      gkyl_dg_inv_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo,
        &sbapp->local_lower_ghost[d]
      );
      gkyl_dg_inv_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo,
        &sbapp->local_upper_ghost[d]
      );
      gkyl_array_copy_range_to_range(
        jacgeo, geo_surf.jacobgeo, &sbapp->local_lower_ghost[d], &sbapp->local_lower_skin[d]
      );
      gkyl_array_copy_range(jacgeo, geo_surf.jacobgeo, &sbapp->local_upper_ghost[d]);
      gkyl_dg_mul_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo, 0,
        geo_surf.jacobgeo_ratio, &sbapp->local_lower_ghost[d]
      );
      gkyl_dg_mul_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo, 0,
        geo_surf.jacobgeo_ratio, &sbapp->local_upper_ghost[d]
      );
      gkyl_array_clear_range(geo_surf.jacobgeo_ratio, 0.0, &sbapp->local);
      gkyl_array_shiftc_range(
        geo_surf.jacobgeo_ratio, pow(sqrt(2.0), sbapp->cdim), 0, &sbapp->local
      );

      gkyl_array_release(jacgeo);
    }
  }

  // Keep raw surface phase offsets unchanged. Geometry-only construction has
  // no twist-shift updater requiring inter-block endpoint differences.

  gkyl_free(rank_list);
  gkyl_free(branks);

  // No partial grid: all local blocks and their hard material checks must
  // finish on every rank before any block's geometry is written.
  gkyl_comm_barrier(mbapp->comm);
  gkyl_gyrokinetic_multib_app_write_geometry(mbapp);
  return mbapp;
}

// Allocate only the top-level pointer arrays; all state data are borrowed.
static void
gyrokinetic_multib_fdot_args_init(struct gkyl_gyrokinetic_multib_app *app)
{
  struct gkyl_gyrokinetic_multib_fdot_args *args = &app->fdot_args;

  args->nblocks_local = app->num_local_blocks;

  args->num_species = app->num_species;
  size_t num_charged = (size_t)app->num_local_blocks * app->num_species;
  args->fin = num_charged ? gkyl_calloc(num_charged, sizeof(*args->fin)) : NULL;
  args->fout = num_charged ? gkyl_calloc(num_charged, sizeof(*args->fout)) : NULL;
  args->smom_in = num_charged ? gkyl_calloc(num_charged, sizeof(*args->smom_in)) : NULL;
  args->smom_out = num_charged ? gkyl_calloc(num_charged, sizeof(*args->smom_out)) : NULL;

  args->num_neut_species = app->num_neut_species;
  size_t num_neut = (size_t)app->num_local_blocks * app->num_neut_species;
  args->fin_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->fin_neut)) : NULL;
  args->fout_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->fout_neut)) : NULL;
  args->smom_in_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->smom_in_neut)) : NULL;
  args->smom_out_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->smom_out_neut)) : NULL;
}

// Release pointer storage without releasing any borrowed state arrays.
static void
gyrokinetic_multib_fdot_args_release(struct gkyl_gyrokinetic_multib_fdot_args *args)
{
  gkyl_free(args->fin);
  gkyl_free(args->fout);
  gkyl_free(args->smom_in);
  gkyl_free(args->smom_out);

  gkyl_free(args->fin_neut);
  gkyl_free(args->fout_neut);
  gkyl_free(args->smom_in_neut);
  gkyl_free(args->smom_out_neut);
}

static gkyl_gyrokinetic_multib_app *
gyrokinetic_multib_app_new_impl(const struct gkyl_gyrokinetic_multib *mbinp)
{
  // Reject invalid declarations before communicator access or app allocation.
  if (!gkyl_gyrokinetic_multib_app_geometry_preflight(mbinp)) {
    return 0;
  }
  if (!multib_setup_agrees(mbinp->comm, gyrokinetic_multib_opoint_preflight(mbinp))) {
    return 0;
  }
  if (!multib_setup_agrees(mbinp->comm, gyrokinetic_multib_material_preflight(mbinp))) {
    return 0;
  }

  int my_rank, num_ranks;
  gkyl_comm_get_rank(mbinp->comm, &my_rank);
  gkyl_comm_get_size(mbinp->comm, &num_ranks);

  int tot_max[2];
  calc_tot_and_max_cuts(mbinp->gk_block_geom, tot_max);
  if ((num_ranks > tot_max[0]) || (num_ranks < tot_max[1])) {
    fprintf(
      stderr, "\nSpecified %d total cuts but provided %d processes, \
and the maximum number of cuts in a block is %d\n\n",
      tot_max[0], num_ranks, tot_max[1]
    );
    return 0;
  }

  struct gkyl_gyrokinetic_multib_app *mbapp = gkyl_malloc(sizeof(*mbapp));
  mbapp->fdot_args = (struct gkyl_gyrokinetic_multib_fdot_args){0};

  strcpy(mbapp->name, mbinp->name);
  mbapp->comm = gkyl_comm_acquire(mbinp->comm);
  mbapp->use_gpu = mbinp->use_gpu;

  multib_init_io(mbinp, mbapp);

  multib_tok_orient_blocks(mbinp->gk_block_geom, mbapp);

  int cdim = gkyl_gk_block_geom_ndim(mbapp->gk_block_geom);
  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);

  // Construct round-robin decomposition.
  int *branks = gkyl_malloc(sizeof(int[num_blocks]));
  for (int i = 0; i < num_blocks; ++i) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, i);
    branks[i] = calc_cuts(cdim, bgi->cuts);
  }
  mbapp->round_robin = gkyl_rrobin_decomp_new(num_ranks, num_blocks, branks);

  int num_local_blocks = 0;
  mbapp->local_blocks = gkyl_malloc(sizeof(int[num_blocks]));

  int lidx = 0;
  int *rank_list = gkyl_malloc(sizeof(int[num_ranks])); // This is larger than needed.

  mbapp->decomp = gkyl_malloc(num_blocks * sizeof(struct gkyl_rect_decomp *));

  // Construct list of block communicators: there are as many
  // communicators as blocks. Not all communicators are valid on each
  // rank. The total number of valid communicators is
  // num_local_blocks.
  mbapp->block_comms = gkyl_malloc(num_blocks * sizeof(struct gkyl_comm *));
  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rrobin_decomp_getranks(mbapp->round_robin, i, rank_list);

    bool is_my_rank_in_decomp = has_int(branks[i], my_rank, rank_list);

    if (is_my_rank_in_decomp) {
      mbapp->local_blocks[lidx++] = i;
      num_local_blocks += 1;
    }

    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, i);
    struct gkyl_range block_global_range;
    gkyl_create_global_range(cdim, bgi->cells, &block_global_range);

    mbapp->decomp[i] = gkyl_rect_decomp_new_from_cuts(cdim, bgi->cuts, &block_global_range);

    bool status;
    mbapp->block_comms[i] = gkyl_comm_create_comm_from_ranks(
      mbinp->comm, branks[i], rank_list, mbapp->decomp[i], &status
    );
  }

  mbapp->num_local_blocks = num_local_blocks;

  // Write the block topo file.
  gkyl_gyrokinetic_multib_app_write_topo(mbapp);

  printf("Rank %d handles %d Apps\n", my_rank, num_local_blocks);
  for (int i = 0; i < num_local_blocks; ++i) {
    printf("  Rank %d handles block %d\n", my_rank, mbapp->local_blocks[i]);
  }

  mbapp->num_species = 0;
  mbapp->num_neut_species = 0;
  mbapp->update_field = 0;
  mbapp->singleb_apps = 0;

  if (num_local_blocks > 0) {
    mbapp->num_species = mbinp->num_species;
    mbapp->num_neut_species = mbinp->num_neut_species;
    mbapp->update_field =
      !mbinp->skip_field; // Note inversion of truth value (default: update field).

    mbapp->singleb_apps = gkyl_malloc(num_local_blocks * sizeof(struct gkyl_gyrokinetic_app *));
  }

  for (int i = 0; i < mbinp->num_species; ++i) {
    strcpy(mbapp->species_name[i], mbinp->species[i].name);
  }

  for (int i = 0; i < mbinp->num_neut_species; ++i) {
    strcpy(mbapp->neut_species_name[i], mbinp->neut_species[i].name);
  }

  // Create single-block grids and geometries.
  for (int i = 0; i < num_local_blocks; ++i) {
    mbapp->singleb_apps[i] = singleb_app_new_geom(mbinp, mbapp->local_blocks[i], mbapp);
  }

  // Create connections needed for conf-space syncs.
  int ghost[] = {1, 1, 1};
  mbapp->mbcc_sync_conf = gkyl_malloc(sizeof(struct gkyl_mbcc_sr));
  mbapp->mbcc_sync_conf->send =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  mbapp->mbcc_sync_conf->recv =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));

  for (int bI = 0; bI < num_local_blocks; ++bI) {
    int bid = mbapp->local_blocks[bI];

    gkyl_rrobin_decomp_getranks(mbapp->round_robin, bid, rank_list);
    int brank = -1;
    for (int i = 0; i < branks[bid]; ++i) {
      if (rank_list[i] == my_rank) {
        brank = i;
      }
    }

    mbapp->mbcc_sync_conf->recv[bI] = gkyl_multib_comm_conn_new_recv(
      bid, brank, ghost, &mbapp->block_topo->conn[bid], mbapp->decomp
    );
    mbapp->mbcc_sync_conf->send[bI] = gkyl_multib_comm_conn_new_send(
      bid, brank, ghost, &mbapp->block_topo->conn[bid], mbapp->decomp
    );

    struct gkyl_multib_comm_conn *mbcc_s = mbapp->mbcc_sync_conf->send[bI],
                                 *mbcc_r = mbapp->mbcc_sync_conf->recv[bI];
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[bI];

    for (int ns = 0; ns < mbcc_s->num_comm_conn; ++ns) {
      // Translate the "rank" in gkyl_multib_comm_conn (right now it is a rank index).
      struct gkyl_comm_conn *ccs = &mbcc_s->comm_conn[ns];
      int rankIdx = ccs->rank;
      gkyl_rrobin_decomp_getranks(mbapp->round_robin, ccs->block_id, rank_list);
      ccs->rank = rank_list[rankIdx];
      // Make range a sub range.
      gkyl_sub_range_init(&ccs->range, &sbapp->local_ext, ccs->range.lower, ccs->range.upper);
    }
    for (int nr = 0; nr < mbcc_r->num_comm_conn; ++nr) {
      // Translate the "rank" in gkyl_multib_comm_conn (right now it is a rank index).
      struct gkyl_comm_conn *ccr = &mbcc_r->comm_conn[nr];
      int rankIdx = ccr->rank;
      gkyl_rrobin_decomp_getranks(mbapp->round_robin, ccr->block_id, rank_list);
      ccr->rank = rank_list[rankIdx];
      // Make range a sub range.
      gkyl_sub_range_init(&ccr->range, &sbapp->local_ext, ccr->range.lower, ccr->range.upper);
    }

    // Sort connections according to rank and block ID (needed by NCCL).
    gkyl_multib_comm_conn_sort(mbcc_r);
    gkyl_multib_comm_conn_sort(mbcc_s);
  }

  gyrokinetic_xptcut_optimize(mbinp, mbapp);

  // Set bmag_ref.
  double bmag_min_local = DBL_MAX;
  double bmag_min_global;
  for (int i = 0; i < mbapp->num_local_blocks; ++i) {
    double bmag_min = gkyl_gk_geometry_reduce_bmag(mbapp->singleb_apps[i]->gk_geom, GKYL_MIN);
    bmag_min_local = GKYL_MIN2(bmag_min_local, bmag_min);
  }
  gkyl_comm_allreduce_host(mbapp->comm, GKYL_DOUBLE, GKYL_MIN, 1, &bmag_min_local, &bmag_min_global);

  double bmag_max_local = -DBL_MAX;
  double bmag_max_global;
  for (int i = 0; i < mbapp->num_local_blocks; ++i) {
    double bmag_max = gkyl_gk_geometry_reduce_bmag(mbapp->singleb_apps[i]->gk_geom, GKYL_MAX);
    bmag_max_local = GKYL_MAX2(bmag_max_local, bmag_max);
  }
  gkyl_comm_allreduce_host(mbapp->comm, GKYL_DOUBLE, GKYL_MAX, 1, &bmag_max_local, &bmag_max_global);

  mbapp->bmag_ref = (bmag_max_global + bmag_min_global) / 2.0;

  // See the metric-continuity NOTE in gkyl_gyrokinetic_multib_app_new_geom's
  // identical sync sequence above (geometry-only path): the raw interior
  // geometry synced here is ghost-copied, not reconciled, across interfaces.
  //
  // Sync the conf-space volume Jacobian needed for syncing quantities that include a
  // jacobgeo factor in them.
  struct gkyl_array *jacs_vol[mbapp->num_local_blocks];
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
    jacs_vol[b] = sbapp->gk_geom->geo_int.jacobgeo_ghost;
  }
  // Sync across blocks.
  gkyl_multib_comm_conn_array_transfer(
    mbapp->comm, mbapp->num_local_blocks, mbapp->local_blocks, mbapp->mbcc_sync_conf->send,
    mbapp->mbcc_sync_conf->recv, jacs_vol, jacs_vol
  );

  // Sync the surface conf-space Jacobian, compute its reciprocal, and
  // store its product with the Jacobian of this block (in the ghost cell).
  for (int d = 0; d < cdim; d++) {
    // Sync jacobgeo.
    struct gkyl_array *jacs[mbapp->num_local_blocks];
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
      struct gk_geom_surf geo_surf = sbapp->gk_geom->geo_surf[d];
      jacs[b] = geo_surf.jacobgeo_ratio;
      gkyl_array_copy_range(jacs[b], geo_surf.jacobgeo, &sbapp->local_lower_skin[d]);
      gkyl_array_copy_range_to_range(
        jacs[b], geo_surf.jacobgeo, &sbapp->local_upper_skin[d], &sbapp->local_upper_ghost[d]
      );
    }
    gkyl_multib_comm_conn_array_transfer(
      mbapp->comm, mbapp->num_local_blocks, mbapp->local_blocks, mbapp->mbcc_sync_conf->send,
      mbapp->mbcc_sync_conf->recv, jacs, jacs
    );

    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
      struct gk_geom_surf geo_surf = sbapp->gk_geom->geo_surf[d];
      struct gkyl_array *jacgeo =
        mkarr(mbapp->use_gpu, geo_surf.jacobgeo_ratio->ncomp, geo_surf.jacobgeo_ratio->size);

      // Compute 1/jacobgeo in ghost cells.
      gkyl_array_set_range(jacgeo, 1.0, geo_surf.jacobgeo_ratio, &sbapp->local_lower_ghost[d]);
      gkyl_array_set_range(jacgeo, 1.0, geo_surf.jacobgeo_ratio, &sbapp->local_upper_ghost[d]);
      gkyl_dg_inv_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo,
        &sbapp->local_lower_ghost[d]
      );
      gkyl_dg_inv_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo,
        &sbapp->local_upper_ghost[d]
      );
      // Multiply by the Jacobian of this block.
      gkyl_array_copy_range_to_range(
        jacgeo, geo_surf.jacobgeo, &sbapp->local_lower_ghost[d], &sbapp->local_lower_skin[d]
      );
      gkyl_array_copy_range(jacgeo, geo_surf.jacobgeo, &sbapp->local_upper_ghost[d]);
      gkyl_dg_mul_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo, 0,
        geo_surf.jacobgeo_ratio, &sbapp->local_lower_ghost[d]
      );
      gkyl_dg_mul_op_range(
        &sbapp->gk_geom->surf_basis, 0, geo_surf.jacobgeo_ratio, 0, jacgeo, 0,
        geo_surf.jacobgeo_ratio, &sbapp->local_upper_ghost[d]
      );
      // Set the ratio to 1 in the interior (shouldn't be in use).
      gkyl_array_clear_range(geo_surf.jacobgeo_ratio, 0.0, &sbapp->local);
      gkyl_array_shiftc_range(
        geo_surf.jacobgeo_ratio, pow(sqrt(2.0), sbapp->cdim), 0, &sbapp->local
      );

      gkyl_array_release(jacgeo);
    }
  }

  const struct gkyl_gk_block_geom_info *bgi0 =
    gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, 0);

  if (cdim > 2 && bgi0->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK) {
    gyrokinetic_multib_calc_ts_shift(mbapp);
    int64_t failed = 0, any_failed;
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      failed |= gyrokinetic_app_write_ts_shift(mbapp->singleb_apps[b]);
    }
    gkyl_comm_allreduce_host(mbapp->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
    if (any_failed) {
      gkyl_exit("Required multiblock twist-shift output failed.");
    }
  }

  // Create the rest of the single-block solvers.
  for (int i = 0; i < num_local_blocks; ++i) {
    singleb_app_new_solver(mbinp, mbapp->local_blocks[i], mbapp, mbapp->singleb_apps[i]);
  }

  // Create the MB field app.
  mbapp->field = gk_multib_field_new(mbinp, mbapp);

  // Create connections needed for syncing charged species phase-space quantities.
  mbapp->mbcc_sync_charged = gkyl_malloc(mbapp->num_species * sizeof(struct gkyl_mbcc_sr));
  for (int i = 0; i < mbinp->num_species; ++i) {
    mbapp->mbcc_sync_charged[i].send =
      gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
    mbapp->mbcc_sync_charged[i].recv =
      gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  }
  for (int bI = 0; bI < num_local_blocks; ++bI) {
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[bI];
    struct gkyl_multib_comm_conn *mbcc_cs = mbapp->mbcc_sync_conf->send[bI],
                                 *mbcc_cr = mbapp->mbcc_sync_conf->recv[bI];
    for (int i = 0; i < mbinp->num_species; ++i) {
      mbapp->mbcc_sync_charged[i].send[bI] =
        gkyl_multib_comm_conn_new(mbcc_cs->num_comm_conn, mbcc_cs->comm_conn);
      mbapp->mbcc_sync_charged[i].recv[bI] =
        gkyl_multib_comm_conn_new(mbcc_cr->num_comm_conn, mbcc_cr->comm_conn);
      struct gkyl_multib_comm_conn *mbcc_ps = mbapp->mbcc_sync_charged[i].send[bI],
                                   *mbcc_pr = mbapp->mbcc_sync_charged[i].recv[bI];
      // Extend ranges to include velocity space, and make them a sub range.
      struct gk_species *gks = &sbapp->species[i];
      for (int ns = 0; ns < mbcc_cs->num_comm_conn; ++ns) {
        struct gkyl_comm_conn *ccs_conf = &mbcc_cs->comm_conn[ns];
        struct gkyl_comm_conn *ccs_phase = &mbcc_ps->comm_conn[ns];
        struct gkyl_range phase_r;
        gkyl_range_ten_prod(&phase_r, &ccs_conf->range, &gks->local_vel);
        gkyl_sub_range_init(&ccs_phase->range, &gks->local_ext, phase_r.lower, phase_r.upper);
      }
      for (int nr = 0; nr < mbcc_cr->num_comm_conn; ++nr) {
        struct gkyl_comm_conn *ccs_conf = &mbcc_cr->comm_conn[nr];
        struct gkyl_comm_conn *ccs_phase = &mbcc_pr->comm_conn[nr];
        struct gkyl_range phase_r;
        gkyl_range_ten_prod(&phase_r, &ccs_conf->range, &gks->local_vel);
        gkyl_sub_range_init(&ccs_phase->range, &gks->local_ext, phase_r.lower, phase_r.upper);
      }
    }
  }

  // Create connections needed for syncing neutral species phase-space quantities.
  mbapp->mbcc_sync_neut = gkyl_malloc(mbapp->num_neut_species * sizeof(struct gkyl_mbcc_sr));
  for (int i = 0; i < mbinp->num_neut_species; ++i) {
    mbapp->mbcc_sync_neut[i].send =
      gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
    mbapp->mbcc_sync_neut[i].recv =
      gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  }
  for (int bI = 0; bI < num_local_blocks; ++bI) {
    struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[bI];
    struct gkyl_multib_comm_conn *mbcc_cs = mbapp->mbcc_sync_conf->send[bI],
                                 *mbcc_cr = mbapp->mbcc_sync_conf->recv[bI];
    for (int i = 0; i < mbinp->num_neut_species; ++i) {
      mbapp->mbcc_sync_neut[i].send[bI] =
        gkyl_multib_comm_conn_new(mbcc_cs->num_comm_conn, mbcc_cs->comm_conn);
      mbapp->mbcc_sync_neut[i].recv[bI] =
        gkyl_multib_comm_conn_new(mbcc_cr->num_comm_conn, mbcc_cr->comm_conn);
      struct gkyl_multib_comm_conn *mbcc_ps = mbapp->mbcc_sync_neut[i].send[bI],
                                   *mbcc_pr = mbapp->mbcc_sync_neut[i].recv[bI];
      // Extend ranges to include velocity space, and make them a sub range.
      struct gk_neut_species *gkns = &sbapp->neut_species[i];
      for (int ns = 0; ns < mbcc_cs->num_comm_conn; ++ns) {
        struct gkyl_comm_conn *ccs_conf = &mbcc_cs->comm_conn[ns];
        struct gkyl_comm_conn *ccs_phase = &mbcc_ps->comm_conn[ns];
        struct gkyl_range phase_r;
        gkyl_range_ten_prod(&phase_r, &ccs_conf->range, &gkns->local_vel);
        gkyl_sub_range_init(&ccs_phase->range, &gkns->local_ext, phase_r.lower, phase_r.upper);
      }
      for (int nr = 0; nr < mbcc_cr->num_comm_conn; ++nr) {
        struct gkyl_comm_conn *ccs_conf = &mbcc_cr->comm_conn[nr];
        struct gkyl_comm_conn *ccs_phase = &mbcc_pr->comm_conn[nr];
        struct gkyl_range phase_r;
        gkyl_range_ten_prod(&phase_r, &ccs_conf->range, &gkns->local_vel);
        gkyl_sub_range_init(&ccs_phase->range, &gkns->local_ext, phase_r.lower, phase_r.upper);
      }
    }
  }

  // Sync the effective diffusivity of the anomalous diffusion operator.
  // Assume they either all have anomalous diffusion or none of them do.
  bool any_anomalous_diff = false;
  for (int i = 0; i < mbapp->num_species; ++i) {
    bool has_anomalous_diff = true;
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
      has_anomalous_diff = has_anomalous_diff && sbapp->species[i].anom_diff.anom_diff_id;
    }

    if (has_anomalous_diff) {
      any_anomalous_diff = true;
      // Divide diffD by dz before the transfer
      for (int b = 0; b < mbapp->num_local_blocks; ++b) {
        struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
        int d = 0;
        gkyl_array_scale_range(
          sbapp->species[i].anom_diff.diffD, sbapp->grid.dx[sbapp->cdim - 1], &sbapp->global
        );
      }

      // Sync
      struct gkyl_array *gkad_nu[mbapp->num_local_blocks];
      for (int b = 0; b < mbapp->num_local_blocks; ++b) {
        struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
        gkad_nu[b] = sbapp->species[i].anom_diff.diffD;
      }
      gkyl_multib_comm_conn_array_transfer(
        mbapp->comm, mbapp->num_local_blocks, mbapp->local_blocks, mbapp->mbcc_sync_conf->send,
        mbapp->mbcc_sync_conf->recv, gkad_nu, gkad_nu
      );

      // Multiply by diffD dz after the transfer to achieve rescaling
      for (int b = 0; b < mbapp->num_local_blocks; ++b) {
        struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
        int d = 0;
        gkyl_array_scale_range(
          sbapp->species[i].anom_diff.diffD, 1.0 / sbapp->grid.dx[sbapp->cdim - 1],
          &sbapp->global_ext
        );
      }
    }
  }

  if (any_anomalous_diff) {
    // Sync the interior conf-space reciprocal Jacobian.
    struct gkyl_array *jacs_inv_vol[mbapp->num_local_blocks];
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = mbapp->singleb_apps[b];
      jacs_inv_vol[b] = sbapp->gk_geom->geo_int.jacobgeo_inv;
    }
    gkyl_multib_comm_conn_array_transfer(
      mbapp->comm, mbapp->num_local_blocks, mbapp->local_blocks, mbapp->mbcc_sync_conf->send,
      mbapp->mbcc_sync_conf->recv, jacs_inv_vol, jacs_inv_vol
    );
  }

  mbapp->stat = (struct gkyl_gyrokinetic_stat){};

  mbapp->dts = gkyl_dynvec_new(GKYL_DOUBLE, 1); // Dynvector to store time steps.
  mbapp->is_first_dt_write_call = true;

  gyrokinetic_multib_fdot_args_init(mbapp);

  gkyl_free(rank_list);
  gkyl_free(branks);

  // No partial grid: all local blocks and their hard material checks must
  // finish on every rank before any block's geometry is written.
  gkyl_comm_barrier(mbapp->comm);
  gkyl_gyrokinetic_multib_app_write_geometry(mbapp);
  return mbapp;
}

void
gyrokinetic_multib_calc_field(
  struct gkyl_gyrokinetic_multib_app *app, double tcurr, const struct gkyl_array *fin[]
)
{
  struct timespec wtm = gkyl_wall_clock();
  // Compute fields.
  if (app->update_field) {
    // Solve the field equation.
    gk_multib_field_rhs(app, app->field, fin);
  }
  app->stat.field_tm += gkyl_time_diff_now_sec(wtm);
}

static void
gyrokinetic_multib_apply_bc(
  struct gkyl_gyrokinetic_multib_app *app, double tcurr, struct gkyl_array *distf[],
  struct gkyl_array *distf_neut[]
)
{
  // Apply boundary conditions in each block (including intrablock sync).
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    int li_charged = b * app->num_species;
    int li_neut = b * app->num_neut_species;
    for (int i = 0; i < app->num_species; ++i) {
      gk_species_apply_bc(sbapp, &sbapp->species[i], tcurr, distf[li_charged + i]);
    }
    for (int i = 0; i < app->num_neut_species; ++i) {
      gk_neut_species_apply_bc(sbapp, &sbapp->neut_species[i], distf_neut[li_neut + i]);
    }
  }

  // Sync blocks.
  struct timespec wst = gkyl_wall_clock();
  int cdim = gkyl_gk_block_geom_ndim(app->gk_block_geom);
  for (int i = 0; i < app->num_species; ++i) {
    // Sync charged species.
    struct gkyl_array *fs[app->num_local_blocks];
    for (int b = 0; b < app->num_local_blocks; ++b) {
      int li_charged = b * app->num_species;
      fs[b] = distf[li_charged + i];
    }
    gkyl_multib_comm_conn_array_transfer(
      app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_charged[i].send,
      app->mbcc_sync_charged[i].recv, fs, fs
    );
  }
  app->stat.species_bc_tm += gkyl_time_diff_now_sec(wst);

  struct timespec wst_neut = gkyl_wall_clock();
  struct gkyl_gyrokinetic_app *sbapp0 = app->singleb_apps[0];
  for (int i = 0; i < app->num_neut_species; ++i) {
    // Sync neutral species.
    if (!sbapp0->neut_species[i].info.is_static) {
      struct gkyl_array *fs[app->num_local_blocks];
      for (int b = 0; b < app->num_local_blocks; ++b) {
        int li_neut = b * app->num_neut_species;
        fs[b] = distf_neut[li_neut + i];
      }
      gkyl_multib_comm_conn_array_transfer(
        app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_neut[i].send,
        app->mbcc_sync_neut[i].recv, fs, fs
      );
    }
  }
  app->stat.neut_species_bc_tm += gkyl_time_diff_now_sec(wst_neut);
}

void
gyrokinetic_multib_calc_field_and_apply_bc(
  struct gkyl_gyrokinetic_multib_app *app, double tcurr, struct gkyl_array *distf[],
  struct gkyl_array *distf_neut[]
)
{
  // Compute fields and apply BCs.

  // Compute the field.
  // MF 2024/09/27/: Need the cast here for consistency. Fixing
  // this may require removing 'const' from a lot of places.
  gyrokinetic_multib_calc_field(app, tcurr, (const struct gkyl_array **)distf);

  // Apply boundary conditions.
  struct timespec wst = gkyl_wall_clock();
  gyrokinetic_multib_apply_bc(app, tcurr, distf, distf_neut);
  app->stat.bc_tm += gkyl_time_diff_now_sec(wst);
}

void
gkyl_gyrokinetic_multib_app_apply_ic(gkyl_gyrokinetic_multib_app *app, double t0)
{
  app->tcurr = t0;
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_multib_app_apply_ic_species(app, i, t0);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_multib_app_apply_ic_neut_species(app, i, t0);
  }

  // Compute the fields and apply BCs.
  struct gkyl_array *distf[app->num_species * app->num_local_blocks];
  struct gkyl_array *distf_neut[app->num_neut_species * app->num_local_blocks];
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    int li_charged = b * app->num_species;
    int li_neut = b * app->num_neut_species;
    for (int i = 0; i < app->num_species; ++i) {
      distf[li_charged + i] = sbapp->species[i].f;
    }
    for (int i = 0; i < app->num_neut_species; ++i) {
      distf_neut[li_neut + i] = sbapp->neut_species[i].f;
    }
  }
  gyrokinetic_multib_calc_field_and_apply_bc(app, t0, distf, distf_neut);
}

void
gkyl_gyrokinetic_multib_app_apply_ic_species(gkyl_gyrokinetic_multib_app *app, int sidx, double t0)
{
  app->tcurr = t0;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_apply_ic_species(app->singleb_apps[b], sidx, t0);
  }
  gkyl_comm_barrier(app->comm);
}

void
gkyl_gyrokinetic_multib_app_apply_ic_neut_species(
  gkyl_gyrokinetic_multib_app *app, int sidx, double t0
)
{
  app->tcurr = t0;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_apply_ic_neut_species(app->singleb_apps[b], sidx, t0);
  }
  gkyl_comm_barrier(app->comm);
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_from_file_field(gkyl_gyrokinetic_multib_app *app, const char *fname)
{
  // TO DO
  return (struct gkyl_app_restart_status){};
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_from_file_species(
  gkyl_gyrokinetic_multib_app *app, int sidx, const char *fname
)
{
  // TO DO
  return (struct gkyl_app_restart_status){};
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_from_file_neut_species(
  gkyl_gyrokinetic_multib_app *app, int sidx, const char *fname
)
{
  // TO DO
  return (struct gkyl_app_restart_status){};
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_read_from_frame(gkyl_gyrokinetic_multib_app *app, int frame)
{
  struct gkyl_app_restart_status rstat;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    for (int i = 0; i < app->num_neut_species; i++) {
      int neut_frame = frame;
      if (sbapp->neut_species[i].info.is_static) {
        neut_frame = 0;
      }
      rstat = gkyl_gyrokinetic_app_from_frame_neut_species(sbapp, i, neut_frame);
    }
    for (int i = 0; i < app->num_species; i++) {
      rstat = gkyl_gyrokinetic_app_from_frame_species(sbapp, i, frame);
    }
  }

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    // Compute the fields and apply BCs.
    struct gkyl_array *distf[app->num_species * app->num_local_blocks];
    struct gkyl_array *distf_neut[app->num_neut_species * app->num_local_blocks];
    for (int b = 0; b < app->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
      int li_charged = b * app->num_species;
      int li_neut = b * app->num_neut_species;
      for (int i = 0; i < app->num_species; ++i) {
        distf[li_charged + i] = sbapp->species[i].f;
      }
      for (int i = 0; i < app->num_neut_species; ++i) {
        distf_neut[li_neut + i] = sbapp->neut_species[i].f;
      }
    }
    //    if (app->update_field && gk_field_is_boltzmann(app->field->gkfield_id)) {
    //      for (int i=0; i<app->num_species; ++i) {
    //        struct gk_species *s = &app->species[i];
    //
    //        // Compute advection speeds so we can compute the initial boundary flux.
    //        gkyl_gk_collisionless_flux_alpha_surf(s->calc_gk_vars,
    //          &app->local, &s->local, &s->local_ext, app->field->phi_smooth,
    //          s->alpha_surf, s->sgn_alpha_surf, s->const_sgn_alpha);
    //
    //        // Compute and store (in the ghost cell of of out) the boundary fluxes.
    //        // NOTE: this overwrites ghost cells that may be used for sourcing.
    //        gk_species_bflux_rhs(app, s, &s->bflux, distf[i], distf[i]);
    //      }
    //    }
    gyrokinetic_multib_calc_field_and_apply_bc(app, rstat.stime, distf, distf_neut);
  }

  for (int b = 0; b < app->num_local_blocks; ++b) {
    // Append to existing diagnostics.
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    sbapp->field->is_first_energy_write_call = false;
    sbapp->field->is_first_energy_dot_write_call = false;
    for (int d = 0; d < sbapp->gkbal.num_diags; ++d) {
      sbapp->gkbal.is_first_write[d] = false;
    }
  }
  app->is_first_dt_write_call = false;

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_from_frame_field(gkyl_gyrokinetic_multib_app *app, int frame)
{
  // TO DO
  return (struct gkyl_app_restart_status){};
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_from_frame_species(gkyl_gyrokinetic_multib_app *app, int sidx, int frame)
{
  // TO DO
  return (struct gkyl_app_restart_status){};
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_multib_app_from_frame_neut_species(
  gkyl_gyrokinetic_multib_app *app, int sidx, int frame
)
{
  // TO DO
  return (struct gkyl_app_restart_status){};
}

// private function to handle variable argument list for printing
static void
v_gyrokinetic_multib_app_cout(
  const gkyl_gyrokinetic_multib_app *app, FILE *fp, const char *fmt, va_list argp
)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if ((rank == 0) && fp) {
    vfprintf(fp, fmt, argp);
  }
}

void
gkyl_gyrokinetic_multib_app_cout(
  const gkyl_gyrokinetic_multib_app *app, FILE *fp, const char *fmt, ...
)
{
  va_list argp;
  va_start(argp, fmt);
  v_gyrokinetic_multib_app_cout(app, fp, fmt, argp);
  va_end(argp);
}

void
gkyl_gyrokinetic_multib_app_write_topo(const gkyl_gyrokinetic_multib_app *app)
{
  int64_t status = 0, any_failed;
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (0 == rank) {
    cstr file_name = cstr_from_fmt("%s-block_topo.gkyl", app->name);
    status = gkyl_block_topo_write(app->block_topo, file_name.str);
    cstr_drop(&file_name);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &status, &any_failed);
  if (any_failed) {
    gkyl_exit("Required multiblock topology output failed.");
  }
}

static struct gkyl_gk_geometry_inp
gyrokinetic_multib_geometry_inp_from_block(
  const struct gkyl_gk_block_geom_info *bgi, struct gkyl_comm *comm
)
{
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = bgi->geometry.geometry_id,
    .write_diagnostics = bgi->geometry.write_diagnostics,
    .c2p_ctx = bgi->geometry.c2p_ctx,
    .mapc2p = bgi->geometry.mapc2p,
    .bfield_ctx = bgi->geometry.bfield_ctx,
    .bfield_func = bgi->geometry.bfield_func,
    .efit_info = bgi->geometry.efit_info,
    .tok_grid_info = bgi->geometry.tok_grid_info,
    .mirror_grid_info = bgi->geometry.mirror_grid_info,
    .position_map = 0,
    .comm = comm,
    .world = {bgi->geometry.world[0], bgi->geometry.world[1], bgi->geometry.world[2]},
    .has_LCFS = bgi->geometry.has_LCFS,
    .x_LCFS = bgi->geometry.x_LCFS,
  };
  strncpy(
    geometry_inp.geometry_path, bgi->geometry.geometry_path, sizeof(geometry_inp.geometry_path) - 1
  );
  geometry_inp.geometry_path[sizeof(geometry_inp.geometry_path) - 1] = '\0';
  return geometry_inp;
}

// Host copy of an array (release the result). The diagnostics below read
// geometry arrays element by element, and in GPU runs those live on the device.
static struct gkyl_array *
pointwise_host_copy(const struct gkyl_array *src)
{
  struct gkyl_array *dest = gkyl_array_new(src->type, src->ncomp, src->size);
  gkyl_array_copy(dest, src);
  return dest;
}

// A shared interface report is requested by either endpoint. All ranks use
// the same immutable block declarations before entering collective transfers.
static bool
multib_diag_enabled(const struct gkyl_gyrokinetic_multib_app *app, int bid, int dir, int edge)
{
  const struct gkyl_gk_block_geom_info *block =
    gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
  if (block->geometry.write_diagnostics) {
    return true;
  }
  const struct gkyl_target_edge *peer = &app->block_topo->conn[bid].connections[dir][edge];
  return peer->edge != GKYL_PHYSICAL &&
         gkyl_gk_block_geom_get_block(app->gk_block_geom, peer->bid)->geometry.write_diagnostics;
}

// Query the global declarations, rather than a rank-local set of blocks.
bool
gyrokinetic_multib_diag_any(const struct gkyl_gyrokinetic_multib_app *app)
{
  int count = gkyl_gk_block_geom_num_blocks(app->gk_block_geom);
  for (int bid = 0; bid < count; ++bid) {
    if (gkyl_gk_block_geom_get_block(app->gk_block_geom, bid)->geometry.write_diagnostics) {
      return true;
    }
  }
  return false;
}

// Accumulate coefficient statistics, preserving a separate validity set for
// each quantity rather than filtering raw data by the product's validity.
struct multib_diag_stats {
  long count; // Number of accepted samples.
  double min, max, sum; // Extrema and unweighted sum of accepted samples.
};

static void
multib_diag_stats_add(struct multib_diag_stats *stats, double value)
{
  if (!gk_geometry_interface_value_is_set(value)) {
    return;
  }
  if (!stats->count) {
    stats->min = stats->max = value;
  }
  stats->min = fmin(stats->min, value);
  stats->max = fmax(stats->max, value);
  stats->sum += value;
  ++stats->count;
}

// Append one summary section to the shared interface-statistics document.
static void
multib_diag_stats_write(
  FILE *stream, bool *first, const char *section, int bid, int dir, int edge, const char *quantity,
  const struct multib_diag_stats *stats
)
{
  if (!*first) {
    fputc(',', stream);
  }
  *first = false;
  fprintf(
    stream, "{\"section\":\"%s\",\"block\":%d,\"direction\":%d,\"edge\":%d,\"quantity\":\"%s\",",
    section, bid, dir, edge, quantity
  );
  double missing = gkyl_get_dnan();
  double values[] = {
    stats->count, stats->count ? stats->min : missing, stats->count ? stats->max : missing,
    stats->count ? stats->sum / stats->count : missing
  };
  gk_geometry_diag_numbers(stream, "count,min,max,mean", values, 4);
  fputc('}', stream);
}

// Write raw/ratio/product modal fields on the tangential computational grid.
// Each rank owns its output shard; no face-normal ghost coordinates are stored.
static int
multib_diag_modal_write(
  const struct gkyl_gyrokinetic_app *app, int dir, int edge, int rank, const char *quantity,
  const struct gkyl_range *source_range, const struct gkyl_array *raw,
  const struct gkyl_array *ratio, const struct gkyl_array *product
)
{
  int ndim = app->cdim - 1, count = 0, lower[3] = {1, 1, 1}, upper[3] = {1, 1, 1},
      cells[3] = {1, 1, 1};
  double lo[3] = {0}, hi[3] = {1, 1, 1};
  for (int d = 0; d < app->cdim; ++d) {
    if (d != dir) {
      lower[count] = source_range->lower[d];
      upper[count] = source_range->upper[d];
      cells[count] = app->grid.cells[d];
      lo[count] = app->grid.lower[d];
      hi[count] = app->grid.upper[d];
      ++count;
    }
  }
  if (!ndim) {
    ndim = 1;
  }
  struct gkyl_range range;
  struct gkyl_rect_grid grid;
  gkyl_range_init(&range, ndim, lower, upper);
  gkyl_rect_grid_init(&grid, ndim, lo, hi, cells);
  int nm = raw->ncomp;
  struct gkyl_array *packed = gkyl_array_new(GKYL_DOUBLE, 3 * nm, range.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, source_range);
  long row = 0;
  while (gkyl_range_iter_next(&iter)) {
    long source = gkyl_range_idx(source_range, iter.idx);
    double *dest = gkyl_array_fetch(packed, row++);
    memcpy(dest, gkyl_array_cfetch(raw, source), nm * sizeof(double));
    memcpy(dest + nm, gkyl_array_cfetch(ratio, source), nm * sizeof(double));
    memcpy(dest + 2 * nm, gkyl_array_cfetch(product, source), nm * sizeof(double));
  }
  struct gkyl_msgpack_map_elem fields[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = "Interface modal rescaling."},
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
    {.key = "components", .elem_type = GKYL_MP_STRING, .cval = "raw,ratio,product"},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = (char *)app->gk_geom->surf_basis.id},
    {
      .key = "poly_order",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = app->gk_geom->surf_basis.poly_order,
    },
    {.key = "direction", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = dir},
    {.key = "edge", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = edge},
  };
  int length = sizeof fields / sizeof fields[0];
  const struct gkyl_msgpack_map_elem *list[] = {fields};
  struct gkyl_msgpack_data *meta = gkyl_msgpack_create_union(1, &length, list);
  cstr path =
    cstr_from_fmt("%s-geometry_modal_d%d_e%d_%s_rank%d.gkyl", app->name, dir, edge, quantity, rank);
  int status = gkyl_grid_sub_array_write(&grid, &range, meta, packed, path.str);
  cstr_drop(&path);
  gkyl_msgpack_data_release(meta);
  gkyl_array_release(packed);
  return status;
}

/**
 * Collect modal rescaling products and summaries on locally owned block edges.
 *
 * @param app Multiblock app with optional diagnostic requests.
 * @param stream Optional JSON summary stream; NULL skips summaries, not array files.
 * @param first Whether the next summary is the first JSON record; updated on output.
 * @return Nonzero if any local modal report failed to write.
 */
static int
multib_diag_modal_collect(gkyl_gyrokinetic_multib_app *app, FILE *stream, bool *first)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  int cdim = gkyl_gk_block_geom_ndim(app->gk_block_geom), failed = 0;
  double one = pow(sqrt(2.), cdim - 1);
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sb = app->singleb_apps[b];
    int bid = app->local_blocks[b];
    for (int dir = 0; dir < cdim; ++dir) {
      bool owns_report[2] = {
        sb->local.lower[dir] == sb->global.lower[dir] && multib_diag_enabled(app, bid, dir, 0),
        sb->local.upper[dir] == sb->global.upper[dir] && multib_diag_enabled(app, bid, dir, 1)
      };
      // Interior MPI boundaries have no block-edge report or host buffer to prepare.
      if (!owns_report[0] && !owns_report[1]) {
        continue;
      }
      const struct gk_geom_surf *surf = &sb->gk_geom->geo_surf[dir];
      struct gkyl_array *ratio = pointwise_host_copy(surf->jacobgeo_ratio);
      int nm = ratio->ncomp;
      const char *names[] = {"jacobtot_inv", "B3", "lenr", "cmag"};
      const struct gkyl_array *arrays[] = {surf->jacobtot_inv, surf->B3, surf->lenr, surf->cmag};
      // All four scalar surface fields share this modal layout and cell storage.
      struct gkyl_array *raw = gkyl_array_new(GKYL_DOUBLE, nm, ratio->size);
      struct gkyl_array *product = gkyl_array_new(GKYL_DOUBLE, nm, ratio->size);
      for (int q = 0; q < 4; ++q) {
        struct gkyl_array *host = pointwise_host_copy(arrays[q]);
        assert(host->size == ratio->size);
        gkyl_array_clear(raw, 0);
        gkyl_array_clear(product, 0);
        for (int edge = 0; edge < 2; ++edge) {
          if (!owns_report[edge]) {
            continue;
          }
          const struct gkyl_range *range = edge ? &sb->local_upper_ghost[dir] :
                                                  &sb->local_lower_ghost[dir];
          struct multib_diag_stats rs = {0}, raw_rs = {0}, us = {0}, qrs = {0}, ps = {0};
          struct gkyl_range_iter iter;
          gkyl_range_iter_init(&iter, range);
          while (gkyl_range_iter_next(&iter)) {
            int idx[GKYL_MAX_DIM];
            gkyl_copy_int_arr(cdim, iter.idx, idx);
            // Lower faces are in the lower skin; upper faces are in the upper ghost.
            idx[dir] += edge ? 0 : 1;
            long loc = gkyl_range_idx(&sb->local_ext, iter.idx),
                 face = gkyl_range_idx(&sb->local_ext, idx);
            const double *u = gkyl_array_cfetch(host, face), *r = gkyl_array_cfetch(ratio, loc);
            memcpy(gkyl_array_fetch(raw, loc), u, nm * sizeof(double));
            multib_diag_stats_add(&raw_rs, r[0]);
            multib_diag_stats_add(&rs, r[0] / one);
            if (gk_geometry_interface_value_is_set(u[0]) &&
                gk_geometry_interface_value_is_set(r[0])) {
              multib_diag_stats_add(&us, u[0]);
              multib_diag_stats_add(&qrs, r[0] / one);
              multib_diag_stats_add(&ps, u[0] * r[0] / one);
            }
          }
          gkyl_dg_mul_op_range(&sb->gk_geom->surf_basis, 0, product, 0, raw, 0, ratio, range);
          failed |=
            multib_diag_modal_write(sb, dir, edge, rank, names[q], range, raw, ratio, product);
          if (stream) {
            if (!q) {
              multib_diag_stats_write(
                stream, first, "jacobian_ratio", bid, dir, edge, "coefficient0", &raw_rs
              );
              multib_diag_stats_write(
                stream, first, "jacobian_ratio", bid, dir, edge, "cell_mean", &rs
              );
            }
            multib_diag_stats_write(
              stream, first, "raw_coefficient0", bid, dir, edge, names[q], &us
            );
            multib_diag_stats_write(
              stream, first, "rescaling_ratio", bid, dir, edge, names[q], &qrs
            );
            multib_diag_stats_write(
              stream, first, "estimated_product_coefficient0", bid, dir, edge, names[q], &ps
            );
          }
        }
        gkyl_array_release(host);
      }
      gkyl_array_release(raw);
      gkyl_array_release(product);
      gkyl_array_release(ratio);
    }
  }
  return failed;
}

static void
pointwise_fill_xpt_objective_node(
  double *dest, const struct gkyl_gyrokinetic_multib_app *app, int bid, int edge, int partner_bid,
  int partner_dir, enum gkyl_oriented_edge partner_oriented_edge, int transfer_status,
  bool can_canonicalize, long interface_node_count, const struct gkyl_gk_block_geom_info *local_bgi,
  const struct gkyl_gk_block_geom_info *partner_bgi, const double *local, const double *partner
)
{
  const struct gkyl_tok_geo_grid_inp *local_inp = &local_bgi->geometry.tok_grid_info;
  const struct gkyl_tok_geo_grid_inp *partner_inp = &partner_bgi->geometry.tok_grid_info;
  int partner_edge = gk_geometry_interface_edge_index(partner_oriented_edge);
  bool topology_pair_valid =
    local_bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK &&
    partner_bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK &&
    gk_geometry_interface_xptcut_active(local_bgi, gyrokinetic_multib_tok_edge(app, bid, 1, edge)) &&
    gk_geometry_interface_xptcut_active(
      partner_bgi, gyrokinetic_multib_tok_edge(app, partner_bid, 1, partner_edge)
    ) &&
    partner_dir == 1 && gk_geometry_interface_xptcut_pair(local_inp->ftype, partner_inp->ftype);

  double coefficient_scale = fmax(
    1.0,
    fmax(
      fabs(local_inp->relaxed_xptcut_delta_s_coeff), fabs(partner_inp->relaxed_xptcut_delta_s_coeff)
    )
  );
  double bound_scale = fmax(
    1.0,
    fmax(
      fabs(local_inp->relaxed_xptcut_delta_s_bound), fabs(partner_inp->relaxed_xptcut_delta_s_bound)
    )
  );
  bool parameters_match =
    fabs(local_inp->relaxed_xptcut_delta_s_coeff - partner_inp->relaxed_xptcut_delta_s_coeff) <=
      64.0 * DBL_EPSILON * coefficient_scale &&
    fabs(local_inp->relaxed_xptcut_delta_s_bound - partner_inp->relaxed_xptcut_delta_s_bound) <=
      64.0 * DBL_EPSILON * bound_scale &&
    local_inp->relaxed_xptcut == partner_inp->relaxed_xptcut &&
    local_inp->relaxed_xptcut_sweep == partner_inp->relaxed_xptcut_sweep;
  double coefficient = local_inp->relaxed_xptcut_delta_s_coeff;
  double bound = local_inp->relaxed_xptcut_delta_s_bound;
  bool requested_nonzero = coefficient != 0.0;
  bool parameter_valid = parameters_match && gkyl_is_dfinite(coefficient) &&
                         gkyl_is_dfinite(bound) && local_inp->relaxed_xptcut &&
                         ((!requested_nonzero && bound >= 0.0) ||
                          (bound > 0.0 && fabs(coefficient) <= bound * (1.0 + 64.0 * DBL_EPSILON) &&
                           local_inp->relaxed_xptcut_sweep));

  // Reuse the same per-node mismatch helper the diagnostic optimizer uses
  // (gk_geometry_interface_measure), so this report and the optimizer's
  // in-memory objective cannot silently drift apart.
  struct gk_geometry_interface_mismatch mismatch = gk_geometry_interface_measure(local, partner);
  bool local_valid = mismatch.local_valid;
  bool partner_valid = mismatch.partner_valid;
  bool pointwise_constraints_valid = topology_pair_valid && transfer_status == 0 &&
                                     can_canonicalize && parameter_valid &&
                                     mismatch.geometry_constraints_valid;

  double sample_weight = interface_node_count > 0 ? 1.0 / interface_node_count : 0.0;
  // B1(q)=4q(1-q): these unweighted analytic integrals are independent of
  // the displacement bound. The bound is a hard constraint, not a scale.
  double smoothness_dq = (16.0 / 3.0) * coefficient * coefficient;
  double smoothness_d2q = 64.0 * coefficient * coefficient;

  double values[] = {
    topology_pair_valid,
    transfer_status == 0,
    can_canonicalize,
    parameter_valid,
    local_valid,
    partner_valid,
    mismatch.position,
    mismatch.position_scale,
    mismatch.local_flux_residual,
    mismatch.partner_flux_residual,
    mismatch.requested_flux_mismatch,
    mismatch.local_signed_j,
    mismatch.local_abs_j,
    mismatch.partner_signed_j,
    mismatch.partner_abs_j,
    mismatch.local_abs_signed_consistent,
    mismatch.partner_abs_signed_consistent,
    mismatch.epsi_rz,
    mismatch.epsi_phi_raw,
    mismatch.etheta_direction,
    mismatch.etheta_magnitude,
    mismatch.etheta_phi_raw,
    mismatch.jacobian_magnitude,
    smoothness_dq,
    smoothness_d2q,
    mismatch.objective_sample_valid,
    pointwise_constraints_valid,
    sample_weight
  };
  memcpy(dest, values, sizeof values);
}

static void
gyrokinetic_multib_app_write_interface_pointwise_diag(gkyl_gyrokinetic_multib_app *app)
{
  if (!gyrokinetic_multib_diag_any(app)) {
    return;
  }
  int64_t failed = 0, any_failed;
  // Interfaces are pointwise surfaces only in 2x and 3x.
  int cdim = gkyl_gk_block_geom_ndim(app->gk_block_geom);
  if (cdim < 2 || cdim > 3) {
    return;
  }

  // Non-tokamak peers still exchange zero records in mixed configurations.
  // If no tokamak interface exists, none of these records can be consumed.
  int64_t local_active[GKYL_MAX_CDIM + 1] = {0}, active[GKYL_MAX_CDIM + 1];
  for (int b = 0; b < app->num_local_blocks; ++b) {
    int bid = app->local_blocks[b];
    local_active[cdim] = app->singleb_apps[b]->basis.poly_order;
    if (gkyl_gk_block_geom_get_block(app->gk_block_geom, bid)->geometry.geometry_id !=
        GKYL_GEOMETRY_TOKAMAK) {
      continue;
    }
    for (int d = 0; d < cdim; ++d) {
      for (int e = 0; e < 2; ++e) {
        local_active[d] |= app->block_topo->conn[bid].connections[d][e].edge != GKYL_PHYSICAL;
      }
    }
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, cdim + 1, local_active, active);
  bool any_active = false;
  for (int d = 0; d < cdim; ++d) {
    any_active |= active[d] != 0;
  }
  if (!any_active) {
    return;
  }

  int rank;
  gkyl_comm_get_rank(app->comm, &rank);

  int capacity = GKYL_MAX2(1, app->num_local_blocks);
  struct gkyl_efit *efit[capacity];
  bool use_cubics[capacity];
  for (int b = 0; b < app->num_local_blocks; ++b) {
    int bid = app->local_blocks[b];
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    efit[b] = 0;
    use_cubics[b] = false;
    if (bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK) {
      struct gkyl_efit_inp efit_inp = bgi->geometry.efit_info;
      efit_inp.use_gpu = false;
      efit[b] = gkyl_efit_new(&efit_inp);
      use_cubics[b] = bgi->geometry.tok_grid_info.use_cubics;
    }
  }

  for (int d = 0; d < cdim; ++d) {
    if (!active[d]) {
      continue;
    }
    int poly_order = active[cdim];
    int num_quad = poly_order + 1;
    int nodes_per_face = gk_geometry_interface_int_pow(num_quad, cdim - 1);
    int packed_ncomp = 2 * nodes_per_face * POINTWISE_NUM_FIELDS;
    struct gkyl_array *side[capacity];
    struct gkyl_array *side_host[capacity];

    for (int b = 0; b < app->num_local_blocks; ++b) {
      struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
      side[b] = mkarr(app->use_gpu, packed_ncomp, sbapp->local_ext.volume);
      side_host[b] = app->use_gpu ? mkarr(false, packed_ncomp, sbapp->local_ext.volume) : side[b];
      gkyl_array_clear(side_host[b], 0.0);

      if (!efit[b]) {
        if (app->use_gpu) {
          gkyl_array_copy(side[b], side_host[b]);
        }
        continue;
      }

      const struct gk_geom_surf *geo_surf = &sbapp->gk_geom->geo_surf[d];
      struct gkyl_array *mc2p_nodal_fd = pointwise_host_copy(geo_surf->mc2p_nodal_fd);
      struct gkyl_array *dxdz_nodal = pointwise_host_copy(geo_surf->dxdz_nodal);
      struct gkyl_array *jacobgeo_signed_nodal =
        pointwise_host_copy(geo_surf->jacobgeo_signed_nodal);
      struct gkyl_array *jacobgeo_nodal = pointwise_host_copy(geo_surf->jacobgeo_nodal);

      for (int e = 0; e < 2; ++e) {
        bool on_block_edge = e == 0 ? sbapp->local.lower[d] == sbapp->global.lower[d] :
                                      sbapp->local.upper[d] == sbapp->global.upper[d];
        if (!on_block_edge) {
          continue;
        }

        const struct gkyl_range *skin_range = e == 0 ? &sbapp->local_lower_skin[d] :
                                                       &sbapp->local_upper_skin[d];
        struct gkyl_range_iter iter;
        gkyl_range_iter_init(&iter, skin_range);
        while (gkyl_range_iter_next(&iter)) {
          long cell_loc = gkyl_range_idx(&sbapp->local_ext, iter.idx);
          double *packed = gkyl_array_fetch(side_host[b], cell_loc);

          for (int n = 0; n < nodes_per_face; ++n) {
            int remainder = n;
            int surf_idx[GKYL_MAX_DIM] = {0};
            for (int td = 0; td < cdim; ++td) {
              if (td == d) {
                surf_idx[td] = e == 0 ? sbapp->gk_geom->nrange_surf[d].lower[td] :
                                        sbapp->gk_geom->nrange_surf[d].upper[td];
              } else {
                int q = remainder % num_quad;
                remainder /= num_quad;
                surf_idx[td] = sbapp->gk_geom->nrange_surf[d].lower[td] +
                               (iter.idx[td] - sbapp->local.lower[td]) * num_quad + q;
              }
            }
            gk_geometry_interface_fill_record(
              sbapp, efit[b], use_cubics[b], d, surf_idx, mc2p_nodal_fd, dxdz_nodal,
              jacobgeo_signed_nodal, jacobgeo_nodal,
              &packed[(e * nodes_per_face + n) * POINTWISE_NUM_FIELDS]
            );
          }
        }
      }

      gkyl_array_release(mc2p_nodal_fd);
      gkyl_array_release(dxdz_nodal);
      gkyl_array_release(jacobgeo_signed_nodal);
      gkyl_array_release(jacobgeo_nodal);
      if (app->use_gpu) {
        gkyl_array_copy(side[b], side_host[b]);
      }
    }

    int transfer_status = gkyl_multib_comm_conn_array_transfer(
      app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_conf->send,
      app->mbcc_sync_conf->recv, side, side
    );
    if (transfer_status != 0) {
      fprintf(
        stderr, "Pointwise interface geometry transfer failed in direction %d with status %d\n", d,
        transfer_status
      );
    }
    if (app->use_gpu) {
      for (int b = 0; b < app->num_local_blocks; ++b) {
        gkyl_array_copy(side_host[b], side[b]);
      }
    }

    for (int b = 0; b < app->num_local_blocks; ++b) {
      if (!efit[b]) {
        continue;
      }

      struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
      int bid = app->local_blocks[b];
      for (int e = 0; e < 2; ++e) {
        const struct gkyl_target_edge *partner = &app->block_topo->conn[bid].connections[d][e];
        if (partner->edge == GKYL_PHYSICAL) {
          continue;
        }

        bool on_block_edge = e == 0 ? sbapp->local.lower[d] == sbapp->global.lower[d] :
                                      sbapp->local.upper[d] == sbapp->global.upper[d];
        if (!on_block_edge) {
          continue;
        }

        int partner_edge = gk_geometry_interface_edge_index(partner->edge);
        bool same_direction = partner->dir == d;
        bool complementary_edge = partner_edge == 1 - e;
        int orient_sign = gk_geometry_interface_orientation(partner->edge);
        const struct gkyl_range *partner_global = &app->decomp[partner->bid]->parent_range;
        bool conforming = same_direction;
        bool full_tangential_range = true;
        long interface_cell_count = 1, interface_node_count = 1;
        for (int td = 0; td < cdim; ++td) {
          if (td == d) {
            continue;
          }
          int num_cells = gkyl_range_shape(&sbapp->global, td);
          conforming = conforming && num_cells == gkyl_range_shape(partner_global, td);
          full_tangential_range = full_tangential_range &&
                                  gkyl_range_shape(&sbapp->local, td) == num_cells;
          interface_cell_count *= num_cells;
          interface_node_count *= num_cells * (sbapp->basis.poly_order + 1);
        }

        bool can_canonicalize = sbapp->basis.poly_order == 1 && same_direction &&
                                partner_edge >= 0 && orient_sign != 0 && complementary_edge &&
                                conforming &&
                                (orient_sign > 0 || (cdim == 2 && full_tangential_range));
        const char *comparison_status = "canonicalized";
        if (sbapp->basis.poly_order != 1) {
          comparison_status = "unsupported_poly_order";
        } else if (!same_direction) {
          comparison_status = "unsupported_cross_direction";
        } else if (!complementary_edge) {
          comparison_status = "unsupported_noncomplementary_edge";
        } else if (!conforming) {
          comparison_status = "unsupported_nonconforming_interface";
        } else if (orient_sign < 0 && cdim != 2) {
          comparison_status = "unsupported_negative_orientation_3d";
        } else if (orient_sign < 0 && !full_tangential_range) {
          comparison_status = "unsupported_negative_orientation_tangential_decomposition";
        } else if (!can_canonicalize) {
          comparison_status = "unsupported_orientation";
        }
        const struct gkyl_gk_block_geom_info *local_bgi =
          gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
        const struct gkyl_gk_block_geom_info *partner_bgi =
          gkyl_gk_block_geom_get_block(app->gk_block_geom, partner->bid);
        bool unique_xptcut =
          d == 1 && cdim == 2 &&
          (gk_geometry_interface_xptcut_active(
             local_bgi, gyrokinetic_multib_tok_edge(app, bid, 1, e)
           ) ||
           gk_geometry_interface_xptcut_active(
             partner_bgi, gyrokinetic_multib_tok_edge(app, partner->bid, 1, partner_edge)
           )) &&
          gk_geometry_interface_is_owner(bid, d, e, partner->bid, partner->dir, partner_edge);
        const struct gkyl_range *ghost_range = e == 0 ? &sbapp->local_lower_ghost[d] :
                                                        &sbapp->local_upper_ghost[d];

        if (!multib_diag_enabled(app, bid, d, e)) {
          continue;
        }
        struct gkyl_array *records =
          gkyl_array_new(GKYL_DOUBLE, 100, ghost_range->volume * nodes_per_face);
        gkyl_array_clear(records, gkyl_get_dnan());
        long row = 0;
        struct gkyl_range_iter iter;
        gkyl_range_iter_init(&iter, ghost_range);
        while (gkyl_range_iter_next(&iter)) {
          int skin_idx[GKYL_MAX_DIM] = {0};
          gkyl_copy_int_arr(cdim, iter.idx, skin_idx);
          skin_idx[d] += e == 0 ? 1 : -1;
          long skin_loc = gkyl_range_idx(&sbapp->local_ext, skin_idx);
          const double *local_packed = gkyl_array_cfetch(side_host[b], skin_loc);

          int partner_ghost_idx[GKYL_MAX_DIM] = {0};
          gkyl_copy_int_arr(cdim, iter.idx, partner_ghost_idx);
          if (can_canonicalize && orient_sign < 0) {
            int tangent_dir = 1 - d;
            int cell_offset = skin_idx[tangent_dir] - sbapp->global.lower[tangent_dir];
            partner_ghost_idx[tangent_dir] = sbapp->global.upper[tangent_dir] - cell_offset;
          }
          long partner_ghost_loc = gkyl_range_idx(&sbapp->local_ext, partner_ghost_idx);
          const double *partner_packed = gkyl_array_cfetch(side_host[b], partner_ghost_loc);

          long interface_cell = 0, cell_stride = 1;
          for (int td = 0; td < cdim; ++td) {
            if (td == d) {
              continue;
            }
            interface_cell += (skin_idx[td] - sbapp->global.lower[td]) * cell_stride;
            cell_stride *= gkyl_range_shape(&sbapp->global, td);
          }

          for (int n = 0; n < nodes_per_face; ++n) {
            int remainder = n;
            int surf_idx[GKYL_MAX_DIM] = {-1, -1, -1};
            int quad_idx[GKYL_MAX_DIM] = {-1, -1, -1};
            long interface_node = 0, node_stride = 1;
            for (int td = 0; td < cdim; ++td) {
              if (td == d) {
                surf_idx[td] = e == 0 ? sbapp->gk_geom->nrange_surf[d].lower[td] :
                                        sbapp->gk_geom->nrange_surf[d].upper[td];
              } else {
                quad_idx[td] = remainder % num_quad;
                remainder /= num_quad;
                surf_idx[td] = sbapp->gk_geom->nrange_surf[d].lower[td] +
                               (skin_idx[td] - sbapp->local.lower[td]) * num_quad + quad_idx[td];
                long global_node =
                  (skin_idx[td] - sbapp->global.lower[td]) * num_quad + quad_idx[td];
                interface_node += global_node * node_stride;
                node_stride *= gkyl_range_shape(&sbapp->global, td) * num_quad;
              }
            }

            const double *local_record =
              &local_packed[(e * nodes_per_face + n) * POINTWISE_NUM_FIELDS];
            double missing_partner[POINTWISE_NUM_FIELDS] = {0.0};
            int partner_node_ordinal = -1;
            long partner_interface_cell = -1, partner_interface_node = -1;
            if (can_canonicalize) {
              partner_node_ordinal = orient_sign < 0 ? nodes_per_face - 1 - n : n;
              partner_interface_cell = orient_sign < 0 ? interface_cell_count - 1 - interface_cell :
                                                         interface_cell;
              partner_interface_node = orient_sign < 0 ? interface_node_count - 1 - interface_node :
                                                         interface_node;
            }
            const double *partner_native =
              can_canonicalize ?
                &partner_packed
                  [(partner_edge * nodes_per_face + partner_node_ordinal) * POINTWISE_NUM_FIELDS] :
                missing_partner;
            double partner_canonical[POINTWISE_NUM_FIELDS];
            for (int f = 0; f < POINTWISE_NUM_FIELDS; ++f) {
              partner_canonical[f] = 0.0;
            }
            if (can_canonicalize) {
              gk_geometry_interface_canonicalize(d, orient_sign, partner_native, partner_canonical);
            }
            double *record = gkyl_array_fetch(records, row++);
            double identifiers[] = {
              bid,
              d,
              e,
              partner->bid,
              partner->dir,
              partner->edge,
              local_bgi->geometry.tok_grid_info.ftype,
              partner_bgi->geometry.tok_grid_info.ftype,
              orient_sign,
              can_canonicalize,
              transfer_status,
              interface_cell,
              n,
              interface_node,
              partner_interface_cell,
              partner_node_ordinal,
              partner_interface_node,
              skin_idx[0],
              sbapp->cdim > 1 ? skin_idx[1] : -1,
              sbapp->cdim > 2 ? skin_idx[2] : -1,
              surf_idx[0],
              sbapp->cdim > 1 ? surf_idx[1] : -1,
              sbapp->cdim > 2 ? surf_idx[2] : -1,
              quad_idx[0],
              sbapp->cdim > 1 ? quad_idx[1] : -1,
              sbapp->cdim > 2 ? quad_idx[2] : -1,
              unique_xptcut
            };
            memcpy(record, identifiers, sizeof identifiers);
            memcpy(record + 27, local_record, POINTWISE_NUM_FIELDS * sizeof(double));
            memcpy(
              record + 27 + POINTWISE_NUM_FIELDS, partner_native,
              POINTWISE_NUM_FIELDS * sizeof(double)
            );
            memcpy(
              record + 27 + 2 * POINTWISE_NUM_FIELDS, partner_canonical,
              POINTWISE_NUM_FIELDS * sizeof(double)
            );
            for (int side_index = 0; side_index < 3; ++side_index) {
              double *values = record + 27 + side_index * POINTWISE_NUM_FIELDS;
              if (values[POINTWISE_VALID] != 1.) {
                for (int k = 1; k < POINTWISE_NUM_FIELDS; ++k) {
                  values[k] = gkyl_get_dnan();
                }
              }
            }
            if (unique_xptcut) {
              pointwise_fill_xpt_objective_node(
                record + 27 + 3 * POINTWISE_NUM_FIELDS, app, bid, e, partner->bid, partner->dir,
                partner->edge, transfer_status, can_canonicalize, interface_node_count, local_bgi,
                partner_bgi, local_record, partner_canonical
              );
            }
          }
        }
        cstr path =
          cstr_from_fmt("%s-geometry_pointwise_d%d_e%d_rank%d.gkyl", sbapp->name, d, e, rank);
        struct gkyl_msgpack_map_elem parameters[] = {
          {
            .key = "comparison_status",
            .elem_type = GKYL_MP_STRING,
            .cval = (char *)comparison_status,
          },
          {.key = "position_units", .elem_type = GKYL_MP_STRING, .cval = "m,m,rad"},
          {.key = "delta_s_units", .elem_type = GKYL_MP_STRING, .cval = "m"},
          {
            .key = "local_relaxed",
            .elem_type = GKYL_MP_UNSIGNED_INT,
            .uval = local_bgi->geometry.tok_grid_info.relaxed_xptcut,
          },
          {
            .key = "local_sweep",
            .elem_type = GKYL_MP_UNSIGNED_INT,
            .uval = local_bgi->geometry.tok_grid_info.relaxed_xptcut_sweep,
          },
          {
            .key = "local_coefficient",
            .elem_type = GKYL_MP_DOUBLE,
            .dval = local_bgi->geometry.tok_grid_info.relaxed_xptcut_delta_s_coeff,
          },
          {
            .key = "local_bound",
            .elem_type = GKYL_MP_DOUBLE,
            .dval = local_bgi->geometry.tok_grid_info.relaxed_xptcut_delta_s_bound,
          },
          {
            .key = "partner_relaxed",
            .elem_type = GKYL_MP_UNSIGNED_INT,
            .uval = partner_bgi->geometry.tok_grid_info.relaxed_xptcut,
          },
          {
            .key = "partner_sweep",
            .elem_type = GKYL_MP_UNSIGNED_INT,
            .uval = partner_bgi->geometry.tok_grid_info.relaxed_xptcut_sweep,
          },
          {
            .key = "partner_coefficient",
            .elem_type = GKYL_MP_DOUBLE,
            .dval = partner_bgi->geometry.tok_grid_info.relaxed_xptcut_delta_s_coeff,
          },
          {
            .key = "partner_bound",
            .elem_type = GKYL_MP_DOUBLE,
            .dval = partner_bgi->geometry.tok_grid_info.relaxed_xptcut_delta_s_bound,
          },
        };
        failed |= gk_geometry_diag_records(
          path.str, "Interface geometry and X-point cut mismatch.",
          "block,direction,edge,partner_block,partner_direction,partner_edge,ftype,partner_ftype,orientation,canonical_valid,transfer_status,interface_cell,node_in_cell,interface_node,partner_interface_cell,partner_node_in_cell,partner_interface_node,cell_idx0,cell_idx1,cell_idx2,face_idx0,face_idx1,face_idx2,quad_idx0,quad_idx1,quad_idx2,objective_available,local_valid,local_R,local_Z,local_phi,local_psi_requested,local_psi_evaluated,local_psi_residual,local_epsi_R,local_epsi_phi,local_epsi_Z,local_etheta_R,local_etheta_phi,local_etheta_Z,local_jacobian_signed,local_jacobian_abs,partner_native_valid,partner_native_R,partner_native_Z,partner_native_phi,partner_native_psi_requested,partner_native_psi_evaluated,partner_native_psi_residual,partner_native_epsi_R,partner_native_epsi_phi,partner_native_epsi_Z,partner_native_etheta_R,partner_native_etheta_phi,partner_native_etheta_Z,partner_native_jacobian_signed,partner_native_jacobian_abs,partner_canonical_valid,partner_canonical_R,partner_canonical_Z,partner_canonical_phi,partner_canonical_psi_requested,partner_canonical_psi_evaluated,partner_canonical_psi_residual,partner_canonical_epsi_R,partner_canonical_epsi_phi,partner_canonical_epsi_Z,partner_canonical_etheta_R,partner_canonical_etheta_phi,partner_canonical_etheta_Z,partner_canonical_jacobian_signed,partner_canonical_jacobian_abs,topology_valid,transfer_valid,canonicalization_valid,parameters_valid,xptcut_local_valid,xptcut_partner_valid,position_difference,position_scale,local_flux_residual,partner_flux_residual,requested_flux_mismatch,local_signed_j,local_abs_j,partner_signed_j,partner_abs_j,local_j_consistent,partner_j_consistent,epsi_rz_sq,epsi_phi_sq,etheta_direction_sq,etheta_log_magnitude_sq,etheta_phi_sq,jacobian_log_magnitude_sq,smoothness_dq,smoothness_d2q,objective_sample_valid,pointwise_constraints_valid,sample_weight",
          "interface tangential Gauss nodes; normal face endpoints; physical positions R,Z,phi",
          records, parameters, sizeof parameters / sizeof parameters[0]
        );
        cstr_drop(&path);
        gkyl_array_release(records);
      }
    }

    for (int b = 0; b < app->num_local_blocks; ++b) {
      if (app->use_gpu) {
        gkyl_array_release(side_host[b]);
      }
      gkyl_array_release(side[b]);
    }
  }

  for (int b = 0; b < app->num_local_blocks; ++b) {
    if (efit[b]) {
      gkyl_efit_release(efit[b]);
    }
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed && !rank) {
    fprintf(stderr, "Optional pointwise geometry output failed.\n");
  }
}

static const struct gkyl_array *
gyrokinetic_multib_surf_quantity(const struct gk_geom_surf *geo_surf, const char *name)
{
  if (strcmp(name, "jacobgeo") == 0) {
    return geo_surf->jacobgeo;
  }
  if (strcmp(name, "jacobgeo_signed") == 0) {
    return geo_surf->jacobgeo_signed;
  }
  if (strcmp(name, "bmag") == 0) {
    return geo_surf->bmag;
  }
  if (strcmp(name, "jacobtot_inv") == 0) {
    return geo_surf->jacobtot_inv;
  }
  if (strcmp(name, "B3") == 0) {
    return geo_surf->B3;
  }
  if (strcmp(name, "cmag") == 0) {
    return geo_surf->cmag;
  }
  if (strcmp(name, "lenr") == 0) {
    return geo_surf->lenr;
  }
  return 0;
}

/**
 * Pack lower and upper surface values into separate skin-cell component groups.
 *
 * @param app Multiblock app supplying the surface arrays.
 * @param dir Surface-normal direction.
 * @param quantity Name of the scalar surface quantity to pack.
 * @param side Output arrays with twice the source component count, on the same device.
 */
static void
gyrokinetic_multib_copy_surf_quantity_skin(
  gkyl_gyrokinetic_multib_app *app, int dir, const char *quantity, struct gkyl_array **side
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    const struct gk_geom_surf *geo_surf = &sbapp->gk_geom->geo_surf[dir];
    const struct gkyl_array *arr = gyrokinetic_multib_surf_quantity(geo_surf, quantity);

    // Keep each endpoint in its own component group, even for a one-cell skin.
    gkyl_array_clear(side[b], 0.0);
    gkyl_array_set_offset_ncoeff_range(
      side[b], 1.0, arr, arr->ncomp, 0, arr->ncomp, &sbapp->local_upper_ghost[dir]
    );
    gkyl_array_copy_range_to_range(
      side[b], side[b], &sbapp->local_upper_skin[dir], &sbapp->local_upper_ghost[dir]
    );
    gkyl_array_set_offset_ncoeff_range(
      side[b], 1.0, arr, arr->ncomp, 0, 0, &sbapp->local_lower_skin[dir]
    );
  }
}

/**
 * Exchange endpoint coefficients and report differences at owned block interfaces.
 *
 * @param app Multiblock app; all ranks participate in the exchanges.
 * @param fp Optional rank-local JSON stream; NULL still participates in exchanges.
 * @param first Whether the next entry is the first JSON record; updated on output.
 */
static void
gyrokinetic_multib_app_write_interface_partner_diag(
  gkyl_gyrokinetic_multib_app *app, FILE *fp, bool *first
)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  int cdim = gkyl_gk_block_geom_ndim(app->gk_block_geom);
  const char *quantities[] = {"jacobgeo", "jacobgeo_signed", "bmag", "jacobtot_inv", "B3", "cmag",
                              "lenr"};

  for (int d = 0; d < cdim; ++d) {
    for (int q = 0; q < sizeof(quantities) / sizeof(quantities[0]); ++q) {
      struct gkyl_array *side[app->num_local_blocks];
      for (int b = 0; b < app->num_local_blocks; ++b) {
        struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
        const struct gkyl_array *arr =
          gyrokinetic_multib_surf_quantity(&sbapp->gk_geom->geo_surf[d], quantities[q]);
        side[b] = mkarr(app->use_gpu, 2 * arr->ncomp, arr->size);
      }

      gyrokinetic_multib_copy_surf_quantity_skin(app, d, quantities[q], side);
      gkyl_multib_comm_conn_array_transfer(
        app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_conf->send,
        app->mbcc_sync_conf->recv, side, side
      );

      for (int b = 0; b < app->num_local_blocks; ++b) {
        struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
        int bid = app->local_blocks[b];
        struct gkyl_array *side_ho = pointwise_host_copy(side[b]);
        int ncomp = side_ho->ncomp / 2;

        for (int e = 0; e < 2; ++e) {
          const struct gkyl_target_edge *partner = &app->block_topo->conn[bid].connections[d][e];
          bool on_block_edge = e == 0 ? sbapp->local.lower[d] == sbapp->global.lower[d] :
                                        sbapp->local.upper[d] == sbapp->global.upper[d];
          if (!on_block_edge || partner->edge == GKYL_PHYSICAL ||
              !multib_diag_enabled(app, bid, d, e)) {
            continue;
          }

          const struct gkyl_range *ghost_range = e == 0 ? &sbapp->local_lower_ghost[d] :
                                                          &sbapp->local_upper_ghost[d];

          double local_min = DBL_MAX, local_max = -DBL_MAX, local_sum = 0.0;
          double partner_min = DBL_MAX, partner_max = -DBL_MAX, partner_sum = 0.0;
          double diff_min = DBL_MAX, diff_max = -DBL_MAX, diff_l1 = 0.0, diff_l2 = 0.0,
                 diff_maxabs = 0.0;
          double partner_l1 = 0.0, partner_l2 = 0.0;
          long count = 0, cell_count = 0;

          struct gkyl_range_iter iter;
          gkyl_range_iter_init(&iter, ghost_range);
          while (gkyl_range_iter_next(&iter)) {
            int skin_idx[GKYL_MAX_DIM];
            gkyl_copy_int_arr(cdim, iter.idx, skin_idx);
            skin_idx[d] += e == 0 ? 1 : -1;

            long skin_loc = gkyl_range_idx(&sbapp->local_ext, skin_idx);
            long ghost_loc = gkyl_range_idx(&sbapp->local_ext, iter.idx);
            const double *local_val =
              (const double *)gkyl_array_cfetch(side_ho, skin_loc) + e * ncomp;
            const double *partner_val = (const double *)gkyl_array_cfetch(side_ho, ghost_loc) +
                                        gk_geometry_interface_edge_index(partner->edge) * ncomp;

            for (int k = 0; k < ncomp; ++k) {
              double lv = local_val[k], pv = partner_val[k];
              if (!gk_geometry_interface_value_is_set(lv) ||
                  !gk_geometry_interface_value_is_set(pv)) {
                continue;
              }

              double diff = lv - pv;
              local_min = GKYL_MIN2(local_min, lv);
              local_max = GKYL_MAX2(local_max, lv);
              local_sum += lv;
              partner_min = GKYL_MIN2(partner_min, pv);
              partner_max = GKYL_MAX2(partner_max, pv);
              partner_sum += pv;
              diff_min = GKYL_MIN2(diff_min, diff);
              diff_max = GKYL_MAX2(diff_max, diff);
              diff_l1 += fabs(diff);
              diff_l2 += diff * diff;
              diff_maxabs = GKYL_MAX2(diff_maxabs, fabs(diff));
              partner_l1 += fabs(pv);
              partner_l2 += pv * pv;
              count += 1;
            }
            cell_count += 1;
          }

          if (count > 0 && fp) {
            double rel_l1 = partner_l1 > 0.0 ? diff_l1 / partner_l1 : 0.0;
            double rel_l2 = partner_l2 > 0.0 ? sqrt(diff_l2 / partner_l2) : 0.0;
            if (!*first) {
              fputc(',', fp);
            }
            *first = false;
            fprintf(
              fp,
              "{\"section\":\"partner_mismatch\",\"block\":%d,\"direction\":%d,\"edge\":%d,\"partner\":%d,\"partner_direction\":%d,\"partner_edge\":%d,\"quantity\":\"%s\",",
              bid, d, e, partner->bid, partner->dir, partner->edge, quantities[q]
            );
            double values[] = {
              cell_count,
              ncomp,
              count,
              local_min,
              local_max,
              local_sum / count,
              partner_min,
              partner_max,
              partner_sum / count,
              diff_min,
              diff_max,
              diff_l1,
              sqrt(diff_l2),
              diff_maxabs,
              partner_l1 > 0 ? rel_l1 : gkyl_get_dnan(),
              partner_l2 > 0 ? rel_l2 : gkyl_get_dnan()
            };
            gk_geometry_diag_numbers(
              fp,
              "cells,num_modes,accepted_coefficients,local_min,local_max,local_mean,partner_min,partner_max,partner_mean,difference_min,difference_max,L1,L2,maxabs,relative_L1,relative_L2",
              values, sizeof values / sizeof values[0]
            );
            fputc('}', fp);
          }
        }
        gkyl_array_release(side_ho);
      }

      for (int b = 0; b < app->num_local_blocks; ++b) {
        gkyl_array_release(side[b]);
      }
    }
  }
}

// One statistics document, with shared collection for ratios and modal rescaling.
static void
multib_diag_write_interfaces(gkyl_gyrokinetic_multib_app *app)
{
  if (!gyrokinetic_multib_diag_any(app)) {
    return;
  }
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  cstr path = cstr_from_fmt("%s-geometry_interfaces_rank%d.json", app->name, rank);
  FILE *fp = gk_geometry_diag_open(app->comm, path.str, true);
  if (fp) {
    fprintf(
      fp, "{\"Description\":\"Interface coefficient statistics.\",\"rank\":%d,\"records\":[", rank
    );
  }
  bool first = true;
  int64_t failed = multib_diag_modal_collect(app, fp, &first), any_failed;
  gyrokinetic_multib_app_write_interface_partner_diag(app, fp, &first);
  if (fp) {
    fputs("]}\n", fp);
  }
  gk_geometry_diag_close(app->comm, fp, "interface statistics");
  cstr_drop(&path);
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed && !rank) {
    fprintf(stderr, "Optional modal rescaling output failed.\n");
  }
}

void
gkyl_gyrokinetic_multib_app_write_geometry(gkyl_gyrokinetic_multib_app *app)
{
  int64_t failed = 0, any_failed;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    int bid = app->local_blocks[b];
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    struct gkyl_gk_geometry_inp geometry_inp =
      gyrokinetic_multib_geometry_inp_from_block(bgi, app->block_comms[bid]);
    failed |= gyrokinetic_app_write_geometry(app->singleb_apps[b], &geometry_inp);
  }

  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed) {
    gkyl_exit("Required multiblock geometry output failed on one or more ranks.");
  }

  multib_diag_write_interfaces(app);
  gyrokinetic_multib_app_write_interface_pointwise_diag(app);
}

void
gkyl_gyrokinetic_multib_app_write_field(gkyl_gyrokinetic_multib_app *app, double tm, int frame)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_field(app->singleb_apps[b], tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_field_energy(gkyl_gyrokinetic_multib_app *app, double tm)
{
  if (app->update_field) {
    for (int b = 0; b < app->num_local_blocks; ++b) {
      gkyl_gyrokinetic_app_calc_field_energy(app->singleb_apps[b], tm);
    }
  }
}

void
gkyl_gyrokinetic_multib_app_write_field_energy(gkyl_gyrokinetic_multib_app *app)
{
  if (app->update_field) {
    for (int b = 0; b < app->num_local_blocks; ++b) {
      gkyl_gyrokinetic_app_write_field_energy(app->singleb_apps[b]);
    }
  }
}

void
gkyl_gyrokinetic_multib_app_write_eirene(gkyl_gyrokinetic_multib_app *app, double tm, int frame)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_eirene_diagnostics(app->singleb_apps[b], tm, frame);
  }

  struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[0];
  cstr fileNm = cstr_from_fmt("%snew_data_flag", sbapp->eirene->info.output_data_path);
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (0 == rank) {
    FILE *fp = fopen(fileNm.str, "w");
    if (fp == NULL) {
      return;
    }
    fprintf(fp, "%d\n", frame);
    fclose(fp);
  }
  cstr_drop(&fileNm);
}

void
gkyl_gyrokinetic_multib_app_calc_eirene_integrated_diagnostics(
  gkyl_gyrokinetic_multib_app *app, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_eirene_integrated_diagnostics(app->singleb_apps[b], tm);
  }
}

void
gkyl_gyrokinetic_multib_app_write_eirene_integrated_diagnostics(gkyl_gyrokinetic_multib_app *app)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_eirene_integrated_diagnostics(app->singleb_apps[b]);
  }
}

//
// ............. Species outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_write_species(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_mom(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_mom(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_species_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_species_integrated_mom(app->singleb_apps[b], sidx, tm);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_neut_species_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_neut_species_integrated_mom(app->singleb_apps[b], sidx, tm);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_species_boundary_flux_integrated_mom(app->singleb_apps[b], sidx, tm);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_integrated_mom(gkyl_gyrokinetic_multib_app *app, int sidx)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_integrated_mom(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_integrated_mom(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_neut_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_neut_species_boundary_flux_integrated_mom(
      app->singleb_apps[b], sidx, tm
    );
  }
}

void
gkyl_gyrokinetic_multib_app_calc_species_balance(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, double dt
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_species_balance(app->singleb_apps[b], sidx, tm, dt);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_balance(gkyl_gyrokinetic_multib_app *app, int sidx)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_balance(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_neut_species_balance(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, double dt
)
{
  for (int b = 0; b < app->num_local_blocks; b++) {
    gkyl_gyrokinetic_app_calc_neut_species_balance(app->singleb_apps[b], sidx, tm, dt);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_balance(gkyl_gyrokinetic_multib_app *app, int sidx)
{
  for (int b = 0; b < app->num_local_blocks; b++) {
    gkyl_gyrokinetic_app_write_neut_species_balance(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_balance(gkyl_gyrokinetic_multib_app *app, double tm, double dt)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_balance(app->singleb_apps[b], tm, dt);
  }
}

void
gkyl_gyrokinetic_multib_app_write_balance(gkyl_gyrokinetic_multib_app *app)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_balance(app->singleb_apps[b]);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_boundary_flux_integrated_mom(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_boundary_flux_integrated_mom(app->singleb_apps[b], sidx);
  }
}

//
// ............. Source outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_write_species_source(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_source(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_source(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_source(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_source_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_source_mom(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_source_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_source_mom(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_species_source_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_species_source_integrated_mom(app->singleb_apps[b], sidx, tm);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_neut_species_source_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_neut_species_source_integrated_mom(app->singleb_apps[b], sidx, tm);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_source_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_source_integrated_mom(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_source_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_source_integrated_mom(app->singleb_apps[b], sidx);
  }
}

//
// ............. BGK Source outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_calc_species_source_bgk_integrated_diagnostics(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_species_source_bgk_integrated_diagnostics(
      app->singleb_apps[b], sidx, tm
    );
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_source_bgk_integrated_diagnostics(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_source_bgk_integrated_diagnostics(app->singleb_apps[b], sidx);
  }
}

//
// ............. LTE outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_write_species_lte_max_corr_status(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_lte_max_corr_status(app->singleb_apps[b], sidx);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_lte_max_corr_status(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_lte_max_corr_status(app->singleb_apps[b], sidx);
  }
}

//
// ............. Collision outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_write_species_lbo_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_lbo_mom(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_bgk_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_bgk_mom(app->singleb_apps[b], sidx, tm, frame);
  }
}

//
// ............. Radiation outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_write_species_rad_drag(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_rad_drag(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_rad_emissivity(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_rad_emissivity(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_species_rad_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_calc_species_rad_integrated_mom(app->singleb_apps[b], sidx, tm);
  }
}

void
gkyl_gyrokinetic_multib_app_write_species_rad_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, int sidx
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_rad_integrated_mom(app->singleb_apps[b], sidx);
  }
}

//
// ............. Functions that group several outputs for a single species ............... //
//
void
gkyl_gyrokinetic_multib_app_write_species_phase(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  gkyl_gyrokinetic_multib_app_write_species(app, sidx, tm, frame);

  gkyl_gyrokinetic_multib_app_write_species_source(app, sidx, tm, frame);

  gkyl_gyrokinetic_multib_app_write_species_rad_drag(app, sidx, tm, frame);
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_phase(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  gkyl_gyrokinetic_multib_app_write_neut_species(app, sidx, tm, frame);

  gkyl_gyrokinetic_multib_app_write_neut_species_source(app, sidx, tm, frame);
}

void
gkyl_gyrokinetic_multib_app_write_species_conf(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_species_conf(app->singleb_apps[b], sidx, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write_neut_species_conf(
  gkyl_gyrokinetic_multib_app *app, int sidx, double tm, int frame
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_gyrokinetic_app_write_neut_species_conf(app->singleb_apps[b], sidx, tm, frame);
  }
}

//
// ............. Functions that group several species outputs ............... //
//
void
gkyl_gyrokinetic_multib_app_write_mom(gkyl_gyrokinetic_multib_app *app, double tm, int frame)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_species_mom(app, i, tm, frame);
    gkyl_gyrokinetic_multib_app_write_species_source_mom(app, i, tm, frame);
    gkyl_gyrokinetic_multib_app_write_species_lbo_mom(app, i, tm, frame);
    gkyl_gyrokinetic_multib_app_write_species_bgk_mom(app, i, tm, frame);
    gkyl_gyrokinetic_multib_app_write_species_rad_emissivity(app, i, tm, frame);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_neut_species_mom(app, i, tm, frame);
    gkyl_gyrokinetic_multib_app_write_neut_species_source_mom(app, i, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_calc_integrated_mom(
  gkyl_gyrokinetic_multib_app *app, double tm, double dt
)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_multib_app_calc_species_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_species_source_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_species_source_bgk_integrated_diagnostics(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_species_rad_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_species_boundary_flux_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_species_balance(app, i, tm, dt);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_multib_app_calc_neut_species_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_neut_species_source_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_neut_species_boundary_flux_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_multib_app_calc_neut_species_balance(app, i, tm, dt);
  }

  gkyl_gyrokinetic_multib_app_calc_balance(app, tm, dt);

  gkyl_gyrokinetic_multib_app_calc_eirene_integrated_diagnostics(app, tm);
}

void
gkyl_gyrokinetic_multib_app_write_integrated_mom(gkyl_gyrokinetic_multib_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_species_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_species_source_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_species_source_bgk_integrated_diagnostics(app, i);
    gkyl_gyrokinetic_multib_app_write_species_lte_max_corr_status(app, i);
    gkyl_gyrokinetic_multib_app_write_species_rad_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_species_boundary_flux_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_species_balance(app, i);
  }
  gkyl_gyrokinetic_multib_app_write_balance(app);

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_neut_species_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_neut_species_source_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_neut_species_lte_max_corr_status(app, i);
    gkyl_gyrokinetic_multib_app_write_neut_species_boundary_flux_integrated_mom(app, i);
    gkyl_gyrokinetic_multib_app_write_neut_species_balance(app, i);
  }

  gkyl_gyrokinetic_multib_app_write_eirene_integrated_diagnostics(app);
}

void
gkyl_gyrokinetic_multib_app_write_conf(gkyl_gyrokinetic_multib_app *app, double tm, int frame)
{
  gkyl_gyrokinetic_multib_app_write_field(app, tm, frame);

  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_species_conf(app, i, tm, frame);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_neut_species_conf(app, i, tm, frame);
  }

  gkyl_gyrokinetic_multib_app_write_eirene(app, tm, frame);
}

void
gkyl_gyrokinetic_multib_app_write_phase(gkyl_gyrokinetic_multib_app *app, double tm, int frame)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_species_phase(app, i, tm, frame);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_multib_app_write_neut_species_phase(app, i, tm, frame);
  }
}

void
gkyl_gyrokinetic_multib_app_write(gkyl_gyrokinetic_multib_app *app, double tm, int frame)
{
  gkyl_gyrokinetic_multib_app_write_phase(app, tm, frame);

  gkyl_gyrokinetic_multib_app_write_conf(app, tm, frame);
}

//
// ............. End of write functions ............... //
//

struct gkyl_update_status
gkyl_gyrokinetic_multib_update(gkyl_gyrokinetic_multib_app *app, double dt)
{
  app->stat.nup += 1;
  struct timespec wst = gkyl_wall_clock();

  struct gkyl_update_status status = gyrokinetic_multib_update_ssp_rk3(app, dt);
  app->tcurr += status.dt_actual;

  app->stat.time_loop_tm += gkyl_time_diff_now_sec(wst);

  // Check for any CUDA errors during time step
  if (app->use_gpu) {
    checkCuda(cudaGetLastError());
  }

  return status;
}

struct gkyl_gyrokinetic_stat
gkyl_gyrokinetic_multib_app_stat(gkyl_gyrokinetic_multib_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    app->stat.n_iter_corr[i] = 0;
    app->stat.num_corr[i] = 0;
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    app->stat.neut_n_iter_corr[i] = 0;
    app->stat.neut_num_corr[i] = 0;
  }

  for (int b = 0; b < app->num_local_blocks; ++b) {
    // Add time spent on various operations for each local block.
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    struct gkyl_gyrokinetic_stat sb_stat = gkyl_gyrokinetic_app_stat(sbapp);

    app->stat.field_phi_rhs_tm += sb_stat.field_phi_rhs_tm;

    app->stat.species_lte_tm += sb_stat.species_lte_tm;
    app->stat.species_coll_mom_tm += sb_stat.species_coll_mom_tm;
    app->stat.species_coll_tm += sb_stat.species_coll_tm;
    app->stat.species_rad_mom_tm += sb_stat.species_rad_mom_tm;
    app->stat.species_rad_tm += sb_stat.species_rad_tm;
    app->stat.species_react_mom_tm += sb_stat.species_react_mom_tm;
    app->stat.species_react_tm += sb_stat.species_react_tm;
    app->stat.species_omega_cfl_tm += sb_stat.species_omega_cfl_tm;

    app->stat.neut_species_lte_tm += sb_stat.neut_species_lte_tm;
    app->stat.neut_species_coll_mom_tm += sb_stat.neut_species_coll_mom_tm;
    app->stat.neut_species_coll_tm += sb_stat.neut_species_coll_tm;
    app->stat.neut_species_react_mom_tm += sb_stat.neut_species_react_mom_tm;
    app->stat.neut_species_react_tm += sb_stat.neut_species_react_tm;
    app->stat.neut_species_omega_cfl_tm += sb_stat.neut_species_omega_cfl_tm;

    app->stat.species_bc_tm += sb_stat.species_bc_tm;
    app->stat.neut_species_bc_tm += sb_stat.neut_species_bc_tm;

    app->stat.species_io_tm += sb_stat.species_io_tm;
    app->stat.species_diag_calc_tm += sb_stat.species_diag_calc_tm;
    app->stat.species_diag_io_tm += sb_stat.species_diag_io_tm;

    app->stat.neut_species_io_tm += sb_stat.neut_species_io_tm;
    app->stat.neut_species_diag_calc_tm += sb_stat.neut_species_diag_calc_tm;
    app->stat.neut_species_diag_io_tm += sb_stat.neut_species_diag_io_tm;

    app->stat.n_species_omega_cfl += sb_stat.n_species_omega_cfl;
    app->stat.n_mom += sb_stat.n_mom;
    app->stat.n_diag += sb_stat.n_diag;
    app->stat.n_io += sb_stat.n_io;
    app->stat.n_diag_io += sb_stat.n_diag_io;

    app->stat.n_neut_species_omega_cfl += sb_stat.n_neut_species_omega_cfl;
    app->stat.n_neut_mom += sb_stat.n_neut_mom;
    app->stat.n_neut_diag += sb_stat.n_neut_diag;
    app->stat.n_neut_io += sb_stat.n_neut_io;
    app->stat.n_neut_diag_io += sb_stat.n_neut_diag_io;

    for (int i = 0; i < app->num_species; ++i) {
      app->stat.n_iter_corr[i] += sb_stat.n_iter_corr[i];
      app->stat.num_corr[i] += sb_stat.num_corr[i];
    }
    for (int i = 0; i < app->num_neut_species; ++i) {
      app->stat.neut_n_iter_corr[i] += sb_stat.neut_n_iter_corr[i];
      app->stat.neut_num_corr[i] += sb_stat.neut_num_corr[i];
    }

    // Timers not yet computed in app directly.
    app->stat.time_rate_diags_tm += sb_stat.fdot_tm + sb_stat.phidot_tm;
    app->stat.pos_shift_tm += sb_stat.species_pos_shift_tm + sb_stat.neut_species_pos_shift_tm +
                              sb_stat.pos_shift_quasineut_tm;
    app->stat.io_tm += sb_stat.species_io_tm + sb_stat.species_diag_calc_tm +
                       sb_stat.species_diag_io_tm + sb_stat.neut_species_io_tm +
                       sb_stat.neut_species_diag_calc_tm + sb_stat.neut_species_diag_io_tm +
                       sb_stat.field_io_tm + sb_stat.field_diag_calc_tm + sb_stat.field_diag_io_tm +
                       sb_stat.app_io_tm;

    // Additions of several timers.
    app->stat.fwd_euler_sum_tm +=
      sb_stat.species_coll_mom_tm + sb_stat.species_react_mom_tm +
      sb_stat.neut_species_coll_mom_tm + sb_stat.neut_species_react_mom_tm +
      sb_stat.species_rad_mom_tm + sb_stat.species_gyroavg_tm + sb_stat.species_collisionless_tm +
      sb_stat.species_coll_tm + sb_stat.species_diffusion_tm + sb_stat.species_rad_tm +
      sb_stat.species_react_tm + sb_stat.species_bflux_calc_tm + sb_stat.species_bflux_moms_tm +
      sb_stat.species_omega_cfl_tm + sb_stat.species_src_tm +
      sb_stat.neut_species_collisionless_tm + sb_stat.neut_species_coll_tm +
      sb_stat.neut_species_react_tm + sb_stat.neut_species_omega_cfl_tm +
      sb_stat.neut_species_src_tm + sb_stat.dfdt_dt_reduce_tm;

    app->stat.time_rate_diags_sum_tm += sb_stat.fdot_tm + sb_stat.phidot_tm;

    app->stat.pos_shift_sum_tm += sb_stat.species_pos_shift_tm + sb_stat.neut_species_pos_shift_tm +
                                  sb_stat.pos_shift_quasineut_tm;

    app->stat.io_sum_tm += sb_stat.species_io_tm + sb_stat.species_diag_calc_tm +
                           sb_stat.species_diag_io_tm + sb_stat.neut_species_io_tm +
                           sb_stat.neut_species_diag_calc_tm + sb_stat.neut_species_diag_io_tm +
                           sb_stat.field_io_tm + sb_stat.field_diag_calc_tm +
                           sb_stat.field_diag_io_tm + sb_stat.app_io_tm;
  }

  app->stat.fwd_euler_sum_tm += app->stat.fwd_euler_step_f_tm + app->stat.dfdt_dt_reduce_tm;
  app->stat.bc_sum_tm = app->stat.species_bc_tm + app->stat.neut_species_bc_tm;
  app->stat.field_sum_tm = app->stat.field_phi_rhs_tm + app->stat.field_phi_solve_tm;
  app->stat.time_stepper_sum_tm = app->stat.fwd_euler_tm + app->stat.field_tm + app->stat.bc_tm +
                                  app->stat.time_rate_diags_tm + app->stat.pos_shift_tm +
                                  app->stat.time_stepper_arithmetic_tm;

  return app->stat;
}

static inline double
ratio_to_percent(double num, double den, double alt)
{
  return den > 1e-12 ? 100. * num / den : alt;
}

void
gkyl_gyrokinetic_multib_app_print_timings(gkyl_gyrokinetic_multib_app *app, FILE *iostream)
{
  struct gkyl_gyrokinetic_stat *stat = &app->stat;

  double bflux_tm = stat->species_bflux_calc_tm + stat->species_bflux_moms_tm;

  gkyl_gyrokinetic_multib_app_cout(app, iostream, "Timing:\n");
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "  - Time loop:                         %.4e sec.\n", stat->time_loop_tm
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Forward Euler:                   %.4e sec. / %4.2f %%.\n",
    stat->fwd_euler_tm, ratio_to_percent(stat->fwd_euler_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Collision moments (charged):   %.4e sec. / %4.2f %%.\n",
    stat->species_coll_mom_tm, ratio_to_percent(stat->species_coll_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Reaction moments (charged):    %.4e sec. / %4.2f %%.\n",
    stat->species_react_mom_tm,
    ratio_to_percent(stat->species_react_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Collision moments (neutral):   %.4e sec. / %4.2f %%.\n",
    stat->neut_species_coll_mom_tm,
    ratio_to_percent(stat->neut_species_coll_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Reaction moments (neutral):    %.4e sec. / %4.2f %%.\n",
    stat->neut_species_react_mom_tm,
    ratio_to_percent(stat->neut_species_react_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Radiation moments:             %.4e sec. / %4.2f %%.\n",
    stat->species_rad_mom_tm, ratio_to_percent(stat->species_rad_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Species gyroaverage:           %.4e sec. / %4.2f %%.\n",
    stat->species_gyroavg_tm, ratio_to_percent(stat->species_gyroavg_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Collisionless terms (charged): %.4e sec. / %4.2f %%.\n",
    stat->species_collisionless_tm,
    ratio_to_percent(stat->species_collisionless_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Collision terms (charged):     %.4e sec. / %4.2f %%.\n",
    stat->species_coll_tm, ratio_to_percent(stat->species_coll_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Diffusion (charged):           %.4e sec. / %4.2f %%.\n",
    stat->species_diffusion_tm,
    ratio_to_percent(stat->species_diffusion_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Radiation terms:               %.4e sec. / %4.2f %%.\n",
    stat->species_rad_tm, ratio_to_percent(stat->species_rad_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Reaction terms (charged):      %.4e sec. / %4.2f %%.\n",
    stat->species_react_tm, ratio_to_percent(stat->species_react_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Boundary fluxes (charged):     %.4e sec. / %4.2f %%.\n", bflux_tm,
    ratio_to_percent(bflux_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ omega_cfl (charged):           %.4e sec. / %4.2f %%.\n",
    stat->species_omega_cfl_tm,
    ratio_to_percent(stat->species_omega_cfl_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Sources (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_src_tm, ratio_to_percent(stat->species_src_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Collisionless terms (neutral): %.4e sec. / %4.2f %%.\n",
    stat->neut_species_collisionless_tm,
    ratio_to_percent(stat->neut_species_collisionless_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Collision terms (neutral):     %.4e sec. / %4.2f %%.\n",
    stat->neut_species_coll_tm,
    ratio_to_percent(stat->neut_species_coll_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Reaction terms (neutral):      %.4e sec. / %4.2f %%.\n",
    stat->neut_species_react_tm,
    ratio_to_percent(stat->neut_species_react_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ omega_cfl (neutral):           %.4e sec. / %4.2f %%.\n",
    stat->neut_species_omega_cfl_tm,
    ratio_to_percent(stat->neut_species_omega_cfl_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Sources (neutral):             %.4e sec. / %4.2f %%.\n",
    stat->neut_species_src_tm, ratio_to_percent(stat->neut_species_src_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Time step reduction:           %.4e sec. / %4.2f %%.\n",
    stat->dfdt_dt_reduce_tm, ratio_to_percent(stat->dfdt_dt_reduce_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Step f:                        %.4e sec. / %4.2f %%.\n",
    stat->fwd_euler_step_f_tm, ratio_to_percent(stat->fwd_euler_step_f_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->fwd_euler_sum_tm, stat->fwd_euler_tm, 100.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Field solves:                    %.4e sec. / %4.2f %%.\n", stat->field_tm,
    ratio_to_percent(stat->field_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Phi eqn RHS:                   %.4e sec. / %4.2f %%.\n",
    stat->field_phi_rhs_tm, ratio_to_percent(stat->field_phi_rhs_tm, stat->field_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Phi eqn solve:                 %.4e sec. / %4.2f %%.\n",
    stat->field_phi_solve_tm, ratio_to_percent(stat->field_phi_solve_tm, stat->field_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->field_sum_tm, stat->field_tm, 100.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Boundary conditions::            %.4e sec. / %4.2f %%.\n", stat->bc_tm,
    ratio_to_percent(stat->bc_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Species (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_bc_tm, ratio_to_percent(stat->species_bc_tm, stat->bc_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Species (neutral):             %.4e sec. / %4.2f %%.\n",
    stat->neut_species_bc_tm, ratio_to_percent(stat->neut_species_bc_tm, stat->bc_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->bc_sum_tm, stat->bc_tm, 100.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Time rate diagnostics:           %.4e sec. / %4.2f %%.\n",
    stat->time_rate_diags_tm, ratio_to_percent(stat->time_rate_diags_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Charged species:               %.4e sec. / %4.2f %%.\n", stat->fdot_tm,
    ratio_to_percent(stat->fdot_tm, stat->time_rate_diags_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Phi:                           %.4e sec. / %4.2f %%.\n",
    stat->phidot_tm, ratio_to_percent(stat->phidot_tm, stat->time_rate_diags_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->time_rate_diags_sum_tm, stat->time_rate_diags_tm, 100.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Positivity shift:                %.4e sec. / %4.2f %%.\n",
    stat->pos_shift_tm, ratio_to_percent(stat->pos_shift_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Species (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_pos_shift_tm,
    ratio_to_percent(stat->species_pos_shift_tm, stat->pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Species (neutral):             %.4e sec. / %4.2f %%.\n",
    stat->neut_species_pos_shift_tm,
    ratio_to_percent(stat->neut_species_pos_shift_tm, stat->pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Quasineutrality:               %.4e sec. / %4.2f %%.\n",
    stat->pos_shift_quasineut_tm,
    ratio_to_percent(stat->pos_shift_quasineut_tm, stat->pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->pos_shift_sum_tm, stat->pos_shift_tm, 100.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Time stepper arithmetic:         %.4e sec. / %4.2f %%.\n",
    stat->time_stepper_arithmetic_tm,
    ratio_to_percent(stat->time_stepper_arithmetic_tm, stat->time_loop_tm, 0.0)
  );

  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Accounted for:                   %4.2f %%.\n",
    ratio_to_percent(stat->time_stepper_sum_tm, stat->time_loop_tm, 100.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "  - I/O:                               %.4e sec.\n", stat->io_tm
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * f write (charged):               %.4e sec. / %4.2f %%.\n",
    stat->species_io_tm, ratio_to_percent(stat->species_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Species diag calc (charged):     %.4e sec. / %4.2f %%.\n",
    stat->species_diag_calc_tm, ratio_to_percent(stat->species_diag_calc_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Species diag write (charged):    %.4e sec. / %4.2f %%.\n",
    stat->species_diag_io_tm, ratio_to_percent(stat->species_diag_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * f write (neutral):               %.4e sec. / %4.2f %%.\n",
    stat->neut_species_io_tm, ratio_to_percent(stat->neut_species_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Species diag calc (neutral):     %.4e sec. / %4.2f %%.\n",
    stat->neut_species_diag_calc_tm,
    ratio_to_percent(stat->neut_species_diag_calc_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Species diag write (neutral):    %.4e sec. / %4.2f %%.\n",
    stat->neut_species_diag_io_tm, ratio_to_percent(stat->neut_species_diag_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Field write:                     %.4e sec. / %4.2f %%.\n",
    stat->field_io_tm, ratio_to_percent(stat->field_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Field diag calc:                 %.4e sec. / %4.2f %%.\n",
    stat->field_diag_calc_tm, ratio_to_percent(stat->field_diag_calc_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Field diag write:                %.4e sec. / %4.2f %%.\n",
    stat->field_diag_io_tm, ratio_to_percent(stat->field_diag_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Common write:                    %.4e sec. / %4.2f %%.\n",
    stat->app_io_tm, ratio_to_percent(stat->app_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_multib_app_cout(
    app, iostream, "    * Accounted for:                   %4.2f %%.\n",
    ratio_to_percent(stat->io_sum_tm, stat->io_tm, 100.0)
  );
}

void
gkyl_gyrokinetic_multib_app_stat_write(gkyl_gyrokinetic_multib_app *app)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    gkyl_gyrokinetic_app_stat_write(sbapp);
  }
}

void
gkyl_gyrokinetic_multib_app_write_dt(gkyl_gyrokinetic_multib_app *app)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);

  if (rank == 0) {
    // Write integrated diagnostic moments.
    const char *fmt = "%s-%s.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->name, "dt");
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(fileNm, sizeof fileNm, fmt, app->name, "dt");

    struct timespec wtm = gkyl_wall_clock();
    if (app->is_first_dt_write_call) {
      struct gkyl_msgpack_map_elem io_meta_phi[] = {
        {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = "Time step size."},
      };
      int io_meta_len[] = {app->io_meta_basic_len, 1};
      const struct gkyl_msgpack_map_elem *io_meta[] = {app->io_meta_basic, io_meta_phi};
      struct gkyl_msgpack_data *mt =
        gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

      gkyl_dynvec_write_wmeta(app->dts, fileNm, mt);
      app->is_first_dt_write_call = false;
      gkyl_msgpack_data_release(mt);
    } else {
      gkyl_dynvec_awrite(app->dts, fileNm);
    }
    app->stat.app_io_tm += gkyl_time_diff_now_sec(wtm);
    app->stat.n_diag_io += 1;
  }
  gkyl_dynvec_clear(app->dts);
}

void
gkyl_gyrokinetic_multib_app_save_dt(gkyl_gyrokinetic_multib_app *app, double tm, double dt)
{
  gkyl_dynvec_append(app->dts, tm, &dt);
}

void
gkyl_gyrokinetic_multib_app_release_geom(gkyl_gyrokinetic_multib_app *mbapp)
{
  if (mbapp->singleb_apps) {
    for (int i = 0; i < mbapp->num_local_blocks; ++i) {
      gkyl_gyrokinetic_app_release_geom(mbapp->singleb_apps[i]);
    }
    gkyl_free(mbapp->singleb_apps);
  }

  for (int bI = 0; bI < mbapp->num_local_blocks; ++bI) {
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_conf->send[bI]);
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_conf->recv[bI]);
  }
  gkyl_free(mbapp->mbcc_sync_conf->send);
  gkyl_free(mbapp->mbcc_sync_conf->recv);
  gkyl_free(mbapp->mbcc_sync_conf);

  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_comm_release(mbapp->block_comms[i]);
  }
  gkyl_free(mbapp->block_comms);

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(mbapp->decomp[i]);
  }
  gkyl_free(mbapp->decomp);

  gkyl_free(mbapp->local_blocks);

  gkyl_rrobin_decomp_release(mbapp->round_robin);

  gkyl_gk_block_geom_release(mbapp->gk_block_geom);
  gkyl_free(mbapp->tok_theta_reversed);
  gkyl_block_topo_release(mbapp->block_topo);

  gkyl_comm_release(mbapp->comm);

  gkyl_msgpack_map_elem_release(mbapp->io_meta_basic_len, mbapp->io_meta_basic);

  gkyl_free(mbapp);
}

void
gkyl_gyrokinetic_multib_app_release(gkyl_gyrokinetic_multib_app *mbapp)
{
  gyrokinetic_multib_fdot_args_release(&mbapp->fdot_args);

  for (int i = 0; i < mbapp->num_neut_species; ++i) {
    for (int bI = 0; bI < mbapp->num_local_blocks; ++bI) {
      gkyl_multib_comm_conn_release(mbapp->mbcc_sync_neut[i].send[bI]);
      gkyl_multib_comm_conn_release(mbapp->mbcc_sync_neut[i].recv[bI]);
    }
    gkyl_free(mbapp->mbcc_sync_neut[i].send);
    gkyl_free(mbapp->mbcc_sync_neut[i].recv);
  }
  gkyl_free(mbapp->mbcc_sync_neut);

  for (int i = 0; i < mbapp->num_species; ++i) {
    for (int bI = 0; bI < mbapp->num_local_blocks; ++bI) {
      gkyl_multib_comm_conn_release(mbapp->mbcc_sync_charged[i].send[bI]);
      gkyl_multib_comm_conn_release(mbapp->mbcc_sync_charged[i].recv[bI]);
    }
    gkyl_free(mbapp->mbcc_sync_charged[i].send);
    gkyl_free(mbapp->mbcc_sync_charged[i].recv);
  }
  gkyl_free(mbapp->mbcc_sync_charged);

  for (int bI = 0; bI < mbapp->num_local_blocks; ++bI) {
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_conf->send[bI]);
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_conf->recv[bI]);
  }
  gkyl_free(mbapp->mbcc_sync_conf->send);
  gkyl_free(mbapp->mbcc_sync_conf->recv);
  gkyl_free(mbapp->mbcc_sync_conf);

  if (mbapp->singleb_apps) {
    for (int i = 0; i < mbapp->num_local_blocks; ++i) {
      gkyl_gyrokinetic_app_release(mbapp->singleb_apps[i]);
    }
    gkyl_free(mbapp->singleb_apps);
  }

  gk_multib_field_release(mbapp->field);

  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_comm_release(mbapp->block_comms[i]);
  }
  gkyl_free(mbapp->block_comms);

  for (int i = 0; i < num_blocks; ++i) {
    gkyl_rect_decomp_release(mbapp->decomp[i]);
  }
  gkyl_free(mbapp->decomp);

  gkyl_free(mbapp->local_blocks);

  gkyl_rrobin_decomp_release(mbapp->round_robin);

  gkyl_gk_block_geom_release(mbapp->gk_block_geom);
  gkyl_free(mbapp->tok_theta_reversed);
  gkyl_block_topo_release(mbapp->block_topo);

  gkyl_comm_release(mbapp->comm);

  gkyl_dynvec_release(mbapp->dts);

  gkyl_msgpack_map_elem_release(mbapp->io_meta_basic_len, mbapp->io_meta_basic);

  gkyl_free(mbapp);
}
