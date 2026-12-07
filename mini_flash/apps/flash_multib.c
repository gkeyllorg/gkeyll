#include <gkyl_flash_block_geom.h>
#include <gkyl_alloc.h>
#include <gkyl_flash_multib.h>
#include <gkyl_flash_multib_priv.h>
#include <gkyl_flash.h>
#include <gkyl_flash_priv.h>
#include <gkyl_util.h>

#include <assert.h>
#include <stdarg.h>
#include <stddef.h>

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

/**
 * Initialize a new gkyl_flash_app for a single block. This routine is 
 * assumed to be called by a parent app that has already initialized MPI
 * and performed the grid blockwise decomposition.
 * 
 * @param inp 
 * @return gkyl_flash_app* 
 */
static struct gkyl_flash_app *
gkyl_flash_singleb_app_new(
  const struct gkyl_flash_multib_inp *mbinp, int block_id, const struct gkyl_flash_multib_app *mbapp
)
{
  int cdim = mbapp->cdim, vdim = mbapp->vdim;

  const struct gkyl_flash_block_geom_info *bgi =
    gkyl_flash_block_geom_get_block(mbapp->block_geom, block_id);

  struct gkyl_flash_inp inp = {.cdim = cdim, .vdim = vdim};
  snprintf(inp.name, 128 * sizeof(char), "%s_b%d", mbinp->name, block_id);

  for (int d = 0; d < cdim; ++d) {
    inp.cells_fluid[d] = bgi->cells[d];
    inp.lower_conf[d] = bgi->lower[d];
    inp.upper_conf[d] = bgi->upper[d];
    inp.nghost_fluid[d] = mbinp->nghost_flu[d];
    inp.nghost_kinetic[d] = mbinp->nghost_kin[d];
  }

  inp.cfl_frac = mbinp->cfl_frac == 0.0 ? 1.0 : mbinp->cfl_frac;
  inp.fluid_scheme = mbinp->fluid_scheme;

  // Skip initializing a fluid species?
  inp.skip_fluid_species = mbinp->skip_fluid_species;

  // Set up species input parameters
  int num_species = inp.num_species = mbinp->num_species;
  for (int n = 0; n < num_species; ++n) {
    const struct gkyl_flash_multib_species *mb_spec = &mbinp->species[n];

    struct gkyl_flash_species spec_inp = {};
    strcpy(spec_inp.name_kinetic, mb_spec->name_kin);
    strcpy(spec_inp.name_fluid, mb_spec->name_flu);

    spec_inp.mass = mb_spec->mass;
    spec_inp.gas_gamma = mb_spec->gas_gamma;
    spec_inp.rp_type = mb_spec->rp_type;
    spec_inp.entropy_fix = mb_spec->entropy_fix;
    spec_inp.limiter = mb_spec->limiter;
    // spec_inp.collisions = mb_spec->collisions;
    memcpy(&spec_inp.collisions, &mb_spec->collisions, sizeof(mb_spec->collisions));

    // Velocity space grid
    for (int v = 0; v < vdim; ++v) {
      spec_inp.lower[v] = mb_spec->lower[v];
      spec_inp.upper[v] = mb_spec->upper[v];
      spec_inp.cells[v] = mb_spec->cells[v];
    }

    // Fetch the initial conditions input for the current block.
    // Without duplicate_ics, `mb_spec->blocks` holds one entry per global block.
    const struct gkyl_flash_multib_species_inp_per_block *spec_pb = &mb_spec->blocks[0];
    if (!mb_spec->duplicate_ics) {
      spec_pb = 0;
      for (int b = 0; b < mbinp->num_blocks_global; ++b) {
        if (block_id == mb_spec->blocks[b].block_id) {
          spec_pb = &mb_spec->blocks[b];
          break;
        }
      }
      if (!spec_pb) {
        gkyl_exit("Species initial conditions are missing for a block (no matching block_id).");
      }
    }

    // Copy initial condition parameters into species input
    spec_inp.init_dist = spec_pb->init_dist;
    spec_inp.init_fluid = spec_pb->init_fluid;
    spec_inp.ctx = spec_pb->ctx;
    spec_inp.skip_init_dist = spec_pb->skip_init_dist;
    spec_inp.init_dist_from_arrays = spec_pb->init_dist_from_arrays;
    spec_inp.init_dist_moms = spec_pb->init_dist_moms;

    // Set species block boundary conditions
    // By default, skip applying BCs in each direction
    for (int e = 0; e < 2; ++e) {
      spec_inp.bcx[e] = GKYL_SPECIES_SKIP;
      spec_inp.bcy[e] = GKYL_SPECIES_SKIP;
      spec_inp.bcz[e] = GKYL_SPECIES_SKIP;
    }

    // Only worry about physical (domain) BCs;
    // Inter-block communuication uses GKYL_SPECIES_SKIP
    for (int i = 0; i < mb_spec->num_physical_bcs; ++i) {
      if (mb_spec->bcs[i].block_id != block_id) {
        continue;
      }

      int edge = mb_spec->bcs[i].edge;
      enum gkyl_species_bc_type bc_type = mb_spec->bcs[i].bc_type;
      if (mb_spec->bcs[i].dir == 0) {
        spec_inp.bcx[edge] = bc_type;
      } else if (mb_spec->bcs[i].dir == 1) {
        spec_inp.bcy[edge] = bc_type;
      } else if (mb_spec->bcs[i].dir == 2) {
        spec_inp.bcz[edge] = bc_type;
      }
    }

    spec_inp.write_pkpm_diags = mb_spec->write_pkpm_diags;

    // Copy species input into app input
    memcpy(&inp.species[n], &spec_inp, sizeof(struct gkyl_flash_species));
  }

  // Field input parameters
  const struct gkyl_flash_multib_field *mb_field = &mbinp->field;
  struct gkyl_flash_field field_inp = {};
  field_inp.is_static = mb_field->is_static;
  field_inp.epsilon0 = mb_field->epsilon0;
  field_inp.mu0 = mb_field->mu0;
  field_inp.limiter_fac = mb_field->limiter_fac;

  // Fetch field initial conditions for current block
  // Without duplicate_ics, `mb_field->blocks` holds one entry per global block.
  struct gkyl_flash_multib_field_inp_per_block *field_pb = &mb_field->blocks[0];
  if (!mb_field->duplicate_ics) {
    field_pb = 0;
    for (int b = 0; b < mbinp->num_blocks_global; ++b) {
      if (block_id == mb_field->blocks[b].block_id) {
        field_pb = &mb_field->blocks[b];
        break;
      }
    }
    if (!field_pb) {
      gkyl_exit("Field initial conditions are missing for a block (no matching block_id).");
    }
  }
  field_inp.ctx = field_pb->ctx;
  field_inp.init = field_pb->init;
  field_inp.ext_em_ctx = field_pb->ext_em_ctx;
  field_inp.ext_em_init = field_pb->ext_em_init;
  for (int e = 0; e < 2; ++e) {
    field_inp.bcx[e] = field_pb->bcx[e];
    field_inp.bcy[e] = field_pb->bcy[e];
    field_inp.bcz[e] = field_pb->bcz[e];
  }

  // Copy field input into app input
  memcpy(&inp.field, &field_inp, sizeof(struct gkyl_flash_field));

  // Check for periodic domain boundaries
  inp.num_periodic_dir = mbinp->num_periodic_dir;
  for (int d = 0; d < inp.num_periodic_dir; ++d) {
    inp.periodic_dirs[d] = mbinp->periodic_dirs[d];
  }

  inp.skip_fluid_species = mbinp->skip_fluid_species;

  return gkyl_flash_app_new(&inp);
}

static void
flash_multib_app_init_decomp(
  struct gkyl_flash_multib_app *mbapp, struct gkyl_flash_multib_inp *mbinp
)
{
  int num_ranks;
  gkyl_comm_get_size(mbinp->comm, &num_ranks);
  int num_blocks = gkyl_flash_block_geom_num_blocks(mbapp->block_geom);

  int *branks = gkyl_malloc(num_blocks * sizeof(int));

  // Compute number of ranks in each block.
  for (int b = 0; b < num_blocks; ++b) {
    const struct gkyl_flash_block_geom_info *bgi =
      gkyl_flash_block_geom_get_block(mbapp->block_geom, b);
    branks[b] = calc_cuts(mbapp->cdim, bgi->cuts);
  };

  mbapp->decomp_type = mbinp->decomp_type ? mbinp->decomp_type : GKYL_FLASH_MULTIB_DECOMP_RR;
  if (mbapp->decomp_type == GKYL_FLASH_MULTIB_DECOMP_RR) {
    mbapp->round_robin = gkyl_rrobin_decomp_new(num_ranks, num_blocks, branks);
  } else if (mbapp->decomp_type == GKYL_FLASH_MULTIB_DECOMP_LINEAR) {
    mbapp->lin_decomp = gkyl_flash_decomp_new(num_ranks, num_blocks, mbapp->cdim, branks);
  } else {
    gkyl_exit("Unsupported domain decomposition type! Check decomp_type in gkyl_flash_multib_inp.");
  }

  gkyl_free(branks);
}

static void
flash_multib_app_getranks(struct gkyl_flash_multib_app *mbapp, int block_id, int *rank_list)
{
  if (mbapp->decomp_type == GKYL_FLASH_MULTIB_DECOMP_RR) {
    gkyl_rrobin_decomp_getranks(mbapp->round_robin, block_id, rank_list);
  } else {
    // Linear decomposition
    gkyl_flash_decomp_getranks(mbapp->lin_decomp, block_id, rank_list);
  }
}

gkyl_flash_multib_app *
gkyl_flash_multib_app_new(struct gkyl_flash_multib_inp *mbinp)
{
  struct gkyl_flash_multib_app *mbapp = gkyl_malloc(sizeof(struct gkyl_flash_multib_app));
  int my_rank, num_ranks;
  mbapp->comm = gkyl_comm_acquire(mbinp->comm);
  gkyl_comm_get_rank(mbapp->comm, &my_rank);
  gkyl_comm_get_size(mbapp->comm, &num_ranks);

  mbapp->block_geom = gkyl_flash_block_geom_acquire(mbinp->block_geom);
  mbapp->topo = gkyl_flash_block_geom_topo(mbinp->block_geom);
  mbapp->cdim = mbinp->cdim;
  mbapp->vdim = mbinp->vdim;
  mbapp->cfl_frac = mbinp->cfl_frac == 0.0 ? 1.0 : mbinp->cfl_frac;
  strncpy(mbapp->name, mbinp->name, sizeof(mbinp->name));

  // Are we initializing a fluid species?
  mbapp->skip_fluid_species = mbinp->skip_fluid_species;

  int num_blocks = gkyl_flash_block_geom_num_blocks(mbapp->block_geom);
  int *branks = gkyl_malloc(num_blocks * sizeof(int));

  // Initialize global domain decomp, assigning ranks to blocks.
  for (int b = 0; b < num_blocks; ++b) {
    const struct gkyl_flash_block_geom_info *bgi =
      gkyl_flash_block_geom_get_block(mbapp->block_geom, b);
    branks[b] = calc_cuts(mbapp->cdim, bgi->cuts);
  };
  flash_multib_app_init_decomp(mbapp, mbinp);
  mbapp->local_blocks = gkyl_malloc(num_blocks * sizeof(int));

  for (int b = 0; b < num_blocks; ++b) {
    const struct gkyl_flash_block_geom_info *bgi =
      gkyl_flash_block_geom_get_block(mbapp->block_geom, b);
    branks[b] = calc_cuts(mbapp->cdim, bgi->cuts);
  };

  // Construct list of block communicators, one for each block.
  // Each communicator is not necessarily valid on each rank, but there are always
  // num_local_blocks valid communicators on each rank.
  mbapp->block_comms = gkyl_malloc(num_blocks * sizeof(struct gkyl_comm *));

  mbapp->decomps_kin = gkyl_malloc(num_blocks * sizeof(struct gkyl_rect_decomp *));
  mbapp->decomps_flu = gkyl_malloc(num_blocks * sizeof(struct gkyl_rect_decomp *));
  int lidx = 0, num_local_blocks = 0;
  int *rank_list = gkyl_malloc(num_ranks * sizeof(int)); // This is larger than needed.
  for (int i = 0; i < num_blocks; ++i) {
    flash_multib_app_getranks(mbapp, i, rank_list);

    bool is_my_rank_in_decomp = has_int(branks[i], my_rank, rank_list);

    if (is_my_rank_in_decomp) {
      mbapp->local_blocks[lidx++] = i;
      num_local_blocks += 1;
    }

    const struct gkyl_flash_block_geom_info *bgi =
      gkyl_flash_block_geom_get_block(mbapp->block_geom, i);
    struct gkyl_range block_range_kin, block_range_flu;

    // Kinetic range has half the number of cells as the fluid range.
    gkyl_create_global_range(mbapp->cdim, bgi->cells, &block_range_flu);

    int upper_kin[GKYL_MAX_DIM];
    for (int d = 0; d < mbapp->cdim; ++d) {
      upper_kin[d] = (int)(block_range_flu.upper[d] / 2);
    }
    gkyl_create_global_range(mbapp->cdim, upper_kin, &block_range_kin);

    mbapp->decomps_kin[i] =
      gkyl_rect_decomp_new_from_cuts(mbapp->cdim, bgi->cuts, &block_range_kin);

    if (!mbapp->skip_fluid_species) {
      mbapp->decomps_flu[i] =
        gkyl_rect_decomp_new_from_cuts(mbapp->cdim, bgi->cuts, &block_range_flu);
    }

    bool status;
    mbapp->block_comms[i] = gkyl_comm_create_comm_from_ranks(
      mbapp->comm, branks[i], rank_list, mbapp->decomps_kin[i], &status
    );
  }

  mbapp->num_local_blocks = num_local_blocks;
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    printf("Rank %d handles block %d\n", my_rank, mbapp->local_blocks[b]);
  }

  // Ghost cells in each configuration space dimension. Defaults must match
  // those of the single-block apps (1 kinetic, 2 fluid).
  int nghost_flu[3], nghost_kin[3];
  for (int d = 0; d < mbapp->cdim; ++d) {
    nghost_flu[d] = mbinp->nghost_flu[d] != 0 ? mbinp->nghost_flu[d] : 2;
    nghost_kin[d] = mbinp->nghost_kin[d] != 0 ? mbinp->nghost_kin[d] : 1;
  }

  // Initialize single-block apps
  mbapp->block_apps = gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_flash_app *));
  mbapp->num_species = mbinp->num_species;
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    int block_id = mbapp->local_blocks[b];
    mbapp->block_apps[b] = gkyl_flash_singleb_app_new(mbinp, block_id, mbapp);
  }

  // Create send/recv connections for each block
  int block_id;
  mbapp->mbcc_sync_kin = gkyl_malloc(sizeof(struct gkyl_mbcc_sr));
  mbapp->mbcc_sync_kin->recv =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  mbapp->mbcc_sync_kin->send =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    block_id = mbapp->local_blocks[b];

    flash_multib_app_getranks(mbapp, block_id, rank_list);
    int brank = -1;
    for (int i = 0; i < branks[block_id]; ++i) {
      if (rank_list[i] == my_rank) {
        brank = i;
      }
    }

    struct gkyl_multib_comm_conn **recvs_kin = mbapp->mbcc_sync_kin->recv;
    struct gkyl_multib_comm_conn **sends_kin = mbapp->mbcc_sync_kin->send;

    sends_kin[b] = gkyl_multib_comm_conn_new_send(
      block_id, brank, nghost_kin, &mbapp->topo->conn[block_id], mbapp->decomps_kin
    );
    recvs_kin[b] = gkyl_multib_comm_conn_new_recv(
      block_id, brank, nghost_kin, &mbapp->topo->conn[block_id], mbapp->decomps_kin
    );

    // Set rank of partner block for send/recv operations
    struct gkyl_multib_comm_conn *mbcc_kin_s = sends_kin[b], *mbcc_kin_r = recvs_kin[b];
    for (int ns = 0; ns < mbcc_kin_s->num_comm_conn; ++ns) {
      struct gkyl_comm_conn *ccs_kin = &mbcc_kin_s->comm_conn[ns];
      flash_multib_app_getranks(mbapp, ccs_kin->block_id, rank_list);
      ccs_kin->rank = rank_list[ccs_kin->rank];

      // Extend ranges to include velocity space
      struct gkyl_flash_app *sbapp = mbapp->block_apps[b];
      struct gkyl_range phase_range;
      gkyl_range_ten_prod(&phase_range, &ccs_kin->range, &sbapp->species[0].local_vel);

      // Convert data transfer range into a sub-range of the global block range (for indexing).
      gkyl_sub_range_init(
        &ccs_kin->range, &sbapp->species[0].local_ext, phase_range.lower, phase_range.upper
      );
    }

    for (int nr = 0; nr < mbcc_kin_r->num_comm_conn; ++nr) {
      struct gkyl_comm_conn *ccr_kin = &mbcc_kin_r->comm_conn[nr];
      flash_multib_app_getranks(mbapp, ccr_kin->block_id, rank_list);
      ccr_kin->rank = rank_list[ccr_kin->rank];

      // Extend ranges to include velocity space
      struct gkyl_flash_app *sbapp = mbapp->block_apps[b];
      struct gkyl_range phase_range;
      gkyl_range_ten_prod(&phase_range, &ccr_kin->range, &sbapp->species[0].local_vel);

      // Convert data transfer range into a sub-range of the global block range (for indexing).
      gkyl_sub_range_init(
        &ccr_kin->range, &sbapp->species[0].local_ext, phase_range.lower, phase_range.upper
      );
    }
  }

  // Connections for configuration-space arrays on the kinetic grid
  mbapp->mbcc_sync_conf = gkyl_malloc(sizeof(struct gkyl_mbcc_sr));
  mbapp->mbcc_sync_conf->recv =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  mbapp->mbcc_sync_conf->send =
    gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    block_id = mbapp->local_blocks[b];
    struct gkyl_flash_app *sbapp = mbapp->block_apps[b];

    flash_multib_app_getranks(mbapp, block_id, rank_list);
    int brank = -1;
    for (int i = 0; i < branks[block_id]; ++i) {
      if (rank_list[i] == my_rank) {
        brank = i;
      }
    }

    struct gkyl_multib_comm_conn **sends_conf = mbapp->mbcc_sync_conf->send;
    struct gkyl_multib_comm_conn **recvs_conf = mbapp->mbcc_sync_conf->recv;

    sends_conf[b] = gkyl_multib_comm_conn_new_send(
      block_id, brank, nghost_kin, &mbapp->topo->conn[block_id], mbapp->decomps_kin
    );
    recvs_conf[b] = gkyl_multib_comm_conn_new_recv(
      block_id, brank, nghost_kin, &mbapp->topo->conn[block_id], mbapp->decomps_kin
    );

    // Set rank of partner block for send/recv operations
    struct gkyl_multib_comm_conn *mbcc_conf_s = sends_conf[b], *mbcc_conf_r = recvs_conf[b];
    for (int ns = 0; ns < mbcc_conf_s->num_comm_conn; ++ns) {
      struct gkyl_comm_conn *ccs_conf = &mbcc_conf_s->comm_conn[ns];
      flash_multib_app_getranks(mbapp, ccs_conf->block_id, rank_list);
      ccs_conf->rank = rank_list[ccs_conf->rank];

      // Convert data transfer range into a sub-range of the global block range (for indexing).
      gkyl_sub_range_init(
        &ccs_conf->range, &sbapp->local_kinetic_ext, ccs_conf->range.lower, ccs_conf->range.upper
      );
    }
    for (int nr = 0; nr < mbcc_conf_r->num_comm_conn; ++nr) {
      struct gkyl_comm_conn *ccr_conf = &mbcc_conf_r->comm_conn[nr];
      flash_multib_app_getranks(mbapp, ccr_conf->block_id, rank_list);
      ccr_conf->rank = rank_list[ccr_conf->rank];

      // Convert data transfer range into a sub-range of the global block range (for indexing).
      gkyl_sub_range_init(
        &ccr_conf->range, &sbapp->local_kinetic_ext, ccr_conf->range.lower, ccr_conf->range.upper
      );
    }
  }

  // If we have a fluid species, intialize send/recv block communications
  if (!mbapp->skip_fluid_species) {
    mbapp->mbcc_sync_flu = gkyl_malloc(sizeof(struct gkyl_mbcc_sr));
    mbapp->mbcc_sync_flu->recv =
      gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
    mbapp->mbcc_sync_flu->send =
      gkyl_malloc(mbapp->num_local_blocks * sizeof(struct gkyl_multib_comm_conn *));
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      block_id = mbapp->local_blocks[b];
      struct gkyl_flash_app *sbapp = mbapp->block_apps[b];

      flash_multib_app_getranks(mbapp, block_id, rank_list);
      int brank = -1;
      for (int i = 0; i < branks[block_id]; ++i) {
        if (rank_list[i] == my_rank) {
          brank = i;
        }
      }

      struct gkyl_multib_comm_conn **recvs_flu = mbapp->mbcc_sync_flu->recv;
      struct gkyl_multib_comm_conn **sends_flu = mbapp->mbcc_sync_flu->send;

      sends_flu[b] = gkyl_multib_comm_conn_new_send(
        block_id, brank, nghost_flu, &mbapp->topo->conn[block_id], mbapp->decomps_flu
      );
      recvs_flu[b] = gkyl_multib_comm_conn_new_recv(
        block_id, brank, nghost_flu, &mbapp->topo->conn[block_id], mbapp->decomps_flu
      );

      // Set rank of partner block for send/recv operations
      struct gkyl_multib_comm_conn *mbcc_flu_s = sends_flu[b], *mbcc_flu_r = recvs_flu[b];
      for (int ns = 0; ns < mbcc_flu_s->num_comm_conn; ++ns) {
        struct gkyl_comm_conn *ccs_flu = &mbcc_flu_s->comm_conn[ns];
        flash_multib_app_getranks(mbapp, ccs_flu->block_id, rank_list);
        ccs_flu->rank = rank_list[ccs_flu->rank];

        // Convert data transfer range into a sub-range of the global block range (for indexing).
        gkyl_sub_range_init(
          &ccs_flu->range, &sbapp->local_fluid_ext, ccs_flu->range.lower, ccs_flu->range.upper
        );
      }

      for (int nr = 0; nr < mbcc_flu_r->num_comm_conn; ++nr) {
        struct gkyl_comm_conn *ccr_flu = &mbcc_flu_r->comm_conn[nr];
        flash_multib_app_getranks(mbapp, ccr_flu->block_id, rank_list);
        ccr_flu->rank = rank_list[ccr_flu->rank];

        // Convert data transfer range into a sub-range of the global block range (for indexing).
        gkyl_sub_range_init(
          &ccr_flu->range, &sbapp->local_fluid_ext, ccr_flu->range.lower, ccr_flu->range.upper
        );
      }
    }
  }

  mbapp->stat = (struct gkyl_flash_stat){};

  gkyl_free(rank_list);
  gkyl_free(branks);

  return mbapp;
}

void
gkyl_flash_multib_app_apply_ic_species(gkyl_flash_multib_app *app, int sidx, double t0)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_flash_app_apply_ic_species(app->block_apps[b], sidx, t0);
  }
  gkyl_comm_barrier(app->comm);
}

void
gkyl_flash_multib_app_apply_ic_field(gkyl_flash_multib_app *app, double t0)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_flash_app_apply_ic_field(app->block_apps[b], t0);
  }
  gkyl_comm_barrier(app->comm);
}

/**
 * Apply boundary conditions to distribution function and fluid vars for each block.
 * 
 * @param app 
 * @param tcurr 
 * @param distf Pointer to array of distribution functions for each species on each block.
 * @param fluid 
 */
void
gkyl_flash_multib_app_apply_bc(
  gkyl_flash_multib_app *app, double tcurr, struct gkyl_array *distf[], struct gkyl_array *fluid[]
)
{
  // Apply physical boundary conditions to each block. Inter-block boundary conditions
  // are tagged with GKYL_SPECIES_SKIP and are handled after this.
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_flash_app *sbapp = app->block_apps[b];
    int lin_idx = b * app->num_species;
    for (int i = 0; i < app->num_species; ++i) {
      flash_species_apply_bc(sbapp, &sbapp->species[i], distf[lin_idx + i]);

      if (!app->skip_fluid_species) {
        flash_fluid_species_apply_bc(sbapp, &sbapp->fluid_species[i], fluid[lin_idx + i]);
      }
    }
  }

  // Communicate between blocks to fill ghost cells at inter-block boundaries
  for (int i = 0; i < app->num_species; ++i) {
    // Create list of pointers to distf arrays on the local blocks of the current rank
    struct gkyl_array *distf_blocks[app->num_local_blocks];

    for (int b = 0; b < app->num_local_blocks; ++b) {
      int lin_idx = b * app->num_species;
      distf_blocks[b] = distf[lin_idx + i];
    }

    // Sync distribution function
    gkyl_multib_comm_conn_array_transfer(
      app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_kin->send,
      app->mbcc_sync_kin->recv, distf_blocks, distf_blocks
    );
  }

  // Sync inter-block boundaries for fluid variables if necessary
  if (!app->skip_fluid_species) {
    for (int i = 0; i < app->num_species; ++i) {
      // Create list of pointers to distf arrays on the local blocks of the current rank
      struct gkyl_array *fluid_blocks[app->num_local_blocks];

      for (int b = 0; b < app->num_local_blocks; ++b) {
        int lin_idx = b * app->num_species;
        fluid_blocks[b] = fluid[lin_idx + i];
      }

      // Sync fluid vars
      gkyl_multib_comm_conn_array_transfer(
        app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_flu->send,
        app->mbcc_sync_flu->recv, fluid_blocks, fluid_blocks
      );
    }
  }
}

void
gkyl_flash_multib_app_apply_ic(gkyl_flash_multib_app *app, double t0)
{
  struct timespec wst = gkyl_wall_clock();
  app->tcurr = t0;

  // Apply initial conditions to kinetic and fluid species (if applicable)
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_flash_multib_app_apply_ic_species(app, i, app->tcurr);
  }

  // Apply field initial conditions
  gkyl_flash_multib_app_apply_ic_field(app, t0);

  // Apply boundary conditions
  struct gkyl_array *distf[app->num_species * app->num_local_blocks];
  struct gkyl_array *fluid[app->num_species * app->num_local_blocks];
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_flash_app *sbapp = app->block_apps[b];
    int lin_idx = b * app->num_species;
    for (int i = 0; i < app->num_species; ++i) {
      distf[lin_idx + i] = sbapp->species[i].f;
      fluid[lin_idx + i] = sbapp->fluid_species[i].fluid;
    }
  }

  gkyl_flash_multib_app_apply_bc(app, t0, distf, fluid);

  app->stat.init_tm += gkyl_time_diff_now_sec(wst);
}

double
gkyl_flash_multib_app_compute_dt_max(gkyl_flash_multib_app *app)
{
  // Compute maximum stable timestep as global minimum across all blocks/ranks.
  double dt_local = DBL_MAX;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    dt_local = fmin(dt_local, gkyl_flash_app_compute_dt_max(app->block_apps[b]));
  }

  double dt_global;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &dt_local, &dt_global);
  return dt_global;
}

struct gkyl_update_status
flash_multib_kinetic_update_block(gkyl_flash_multib_app *app, int blockId_local, double dt)
{
  struct timespec wst = gkyl_wall_clock();
  struct gkyl_flash_app *sbapp = app->block_apps[blockId_local];

  int ns = sbapp->num_species;
  const struct gkyl_array *fin[ns];
  struct gkyl_array *fout[ns];
  for (int i = 0; i < ns; ++i) {
    fin[i] = sbapp->species[i].f;
    fout[i] = sbapp->species[i].f1;
  }

  struct gkyl_update_status st = {.success = true};
  flash_vlasov_forward_euler(sbapp, dt, fin, fout, &st);

  for (int i = 0; i < ns; ++i) {
    gkyl_array_copy_range(sbapp->species[i].f, fout[i], &sbapp->species[i].local_ext);
  }

  double tm = gkyl_time_diff_now_sec(wst);
  app->stat.fwd_euler_tm += tm;
  app->stat.total_tm += tm;
  return st;
}

void
flash_multib_kinetic_update_sync(gkyl_flash_multib_app *app, double dt)
{
  struct timespec wst = gkyl_wall_clock();
  app->stat.nup += 1;
  app->stat.nfeuler += 1;
  app->tcurr += dt;

  // Physical BCs on each block, then one inter-block sync across all ranks.
  int ns = app->num_species;
  struct gkyl_array *distf[ns * app->num_local_blocks];
  struct gkyl_array *fluid[ns * app->num_local_blocks];
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_flash_app *sbapp = app->block_apps[b];
    for (int i = 0; i < ns; ++i) {
      distf[b * ns + i] = sbapp->species[i].f;
      fluid[b * ns + i] = sbapp->fluid_species[i].fluid;
    }
  }
  gkyl_flash_multib_app_apply_bc(app, app->tcurr, distf, fluid);

  app->stat.total_tm += gkyl_time_diff_now_sec(wst);
}

struct gkyl_update_status
gkyl_flash_multib_app_kinetic_update(gkyl_flash_multib_app *app, double dt0)
{
  struct timespec wst = gkyl_wall_clock();
  double total_tm0 = app->stat.total_tm;

  // Compute maximum stable timestep as global minimum across all blocks/ranks.
  double dt = fmin(dt0, gkyl_flash_multib_app_compute_dt_max(app));

  // Forward Euler update on local blocks, storing the limiting timesteps.
  double dt_local[2] = {DBL_MAX, DBL_MAX}; // [dt_actual, dt_suggested]
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_update_status st_b = flash_multib_kinetic_update_block(app, b, dt);
    dt_local[0] = fmin(dt_local[0], st_b.dt_actual);
    dt_local[1] = fmin(dt_local[1], st_b.dt_suggested);
  }

  // Global limiting timesteps across all ranks.
  double dt_global[2];
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 2, dt_local, dt_global);
  struct gkyl_update_status status = {
    .success = true,
    .dt_actual = dt_global[0],
    .dt_suggested = dt_global[1],
  };

  flash_multib_kinetic_update_sync(app, status.dt_actual);

  // Total time includes the timestep computation and reduction, not just the
  // block updates and sync counted by the helpers.
  app->stat.total_tm = total_tm0 + gkyl_time_diff_now_sec(wst);
  return status;
}

struct gkyl_update_status
gkyl_flash_multib_app_update(gkyl_flash_multib_app *app, double dt0)
{
  app->stat.nup += 1;

  struct timespec wst = gkyl_wall_clock();
  struct gkyl_update_status status;
  if (!app->skip_fluid_species) {
    status = gkyl_flash_multib_update_ssp_rk3(app, dt0);
  } else {
    gkyl_exit(
      "Calling gkyl_flash_multib_update without a fluid species! Try with skip_fluid_species = false in app initialization."
    );
  }
  app->tcurr += status.dt_actual;

  app->stat.total_tm += gkyl_time_diff_now_sec(wst);

  return status;
}

void
gkyl_flash_multib_app_write(gkyl_flash_multib_app *app, double tm, int frame)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_flash_app *sbapp = app->block_apps[b];

    for (int n = 0; n < app->num_species; ++n) {
      gkyl_flash_app_write_species(sbapp, n, tm, frame);

      if (!app->skip_fluid_species) {
        gkyl_flash_app_write_fluid_species(sbapp, n, tm, frame);
      }

      if (sbapp->species[n].info.write_pkpm_diags) {
        gkyl_flash_app_write_pkpm_moms(sbapp, n, tm, frame);
      }
    }
  }
}

// Private function to handle variable argument list for printing.
static void
v_flash_multib_app_cout(const gkyl_flash_multib_app *app, FILE *fp, const char *fmt, va_list argp)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if ((rank == 0) && fp) {
    vfprintf(fp, fmt, argp);
    fflush(fp);
  }
}

void
gkyl_flash_multib_app_cout(const gkyl_flash_multib_app *app, FILE *fp, const char *fmt, ...)
{
  va_list argp;
  va_start(argp, fmt);
  v_flash_multib_app_cout(app, fp, fmt, argp);
  va_end(argp);
}

// Offsets of the timings in struct gkyl_flash_stat. The first
// NUM_MULTIB_STAT_TM are measured by the multi-block app itself; the rest are
// accumulated by the block apps and summed over the blocks local to a rank.
#define NUM_MULTIB_STAT_TM 3
static const size_t flash_stat_tm_offsets[] = {
  offsetof(struct gkyl_flash_stat, total_tm),
  offsetof(struct gkyl_flash_stat, init_tm),
  offsetof(struct gkyl_flash_stat, fwd_euler_tm),

  offsetof(struct gkyl_flash_stat, init_species_tm),
  offsetof(struct gkyl_flash_stat, init_fluid_species_tm),
  offsetof(struct gkyl_flash_stat, init_field_tm),
  offsetof(struct gkyl_flash_stat, field_vars_tm),
  offsetof(struct gkyl_flash_stat, species_mom_tm),
  offsetof(struct gkyl_flash_stat, species_coll_mom_tm),
  offsetof(struct gkyl_flash_stat, coupling_tm),
  offsetof(struct gkyl_flash_stat, species_rhs_tm),
  offsetof(struct gkyl_flash_stat, species_coll_tm),
  offsetof(struct gkyl_flash_stat, fluid_rhs_tm),
  offsetof(struct gkyl_flash_stat, species_bc_tm),
  offsetof(struct gkyl_flash_stat, fluid_species_bc_tm),
  offsetof(struct gkyl_flash_stat, io_tm)
};
#define NUM_STAT_TM (sizeof(flash_stat_tm_offsets) / sizeof(flash_stat_tm_offsets[0]))

// Every double in struct gkyl_flash_stat must be listed above.
_Static_assert(
  sizeof(struct gkyl_flash_stat) ==
    offsetof(struct gkyl_flash_stat, total_tm) + NUM_STAT_TM * sizeof(double),
  "flash_stat_tm_offsets must list every timing in struct gkyl_flash_stat"
);

static inline double *
flash_stat_tm(struct gkyl_flash_stat *st, size_t offset)
{
  return (double *)((char *)st + offset);
}

struct gkyl_flash_multib_stat
gkyl_flash_multib_app_stat(gkyl_flash_multib_app *app)
{
  // Statistics on this rank.
  struct gkyl_flash_stat local = app->stat;
  for (int k = NUM_MULTIB_STAT_TM; k < NUM_STAT_TM; ++k) {
    double *tm = flash_stat_tm(&local, flash_stat_tm_offsets[k]);
    *tm = 0.0;
    for (int b = 0; b < app->num_local_blocks; ++b) {
      *tm += *flash_stat_tm(&app->block_apps[b]->stat, flash_stat_tm_offsets[k]);
    }
  }

  // Reduce timings over ranks.
  double tm_local[NUM_STAT_TM], tm_max[NUM_STAT_TM], tm_sum[NUM_STAT_TM];
  for (int k = 0; k < NUM_STAT_TM; ++k) {
    tm_local[k] = *flash_stat_tm(&local, flash_stat_tm_offsets[k]);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, NUM_STAT_TM, tm_local, tm_max);
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, NUM_STAT_TM, tm_local, tm_sum);

  int num_ranks;
  gkyl_comm_get_size(app->comm, &num_ranks);

  // Counters are identical on all ranks.
  struct gkyl_flash_multib_stat mst = {
    .nup = local.nup,
    .nfeuler = local.nfeuler,
    .nfail = local.nfail,
    .max = local,
    .avg = local,
  };
  for (int k = 0; k < NUM_STAT_TM; ++k) {
    *flash_stat_tm(&mst.max, flash_stat_tm_offsets[k]) = tm_max[k];
    *flash_stat_tm(&mst.avg, flash_stat_tm_offsets[k]) = tm_sum[k] / num_ranks;
  }
  return mst;
}

// Print one timing line as max / avg over ranks, with the average as a
// percentage of ref_avg if ref_avg >= 0.
static void
multib_print_tm(
  const gkyl_flash_multib_app *app, FILE *fp, const char *label, double max, double avg,
  double ref_avg
)
{
  if (ref_avg < 0.0) {
    gkyl_flash_multib_app_cout(app, fp, "%-33s%.4e / %.4e sec.\n", label, max, avg);
  } else {
    gkyl_flash_multib_app_cout(
      app, fp, "%-33s%.4e / %.4e sec. / %6.2f %%\n", label, max, avg, ratio_to_percent(avg, ref_avg)
    );
  }
}

void
gkyl_flash_multib_app_print_timings(gkyl_flash_multib_app *app, FILE *fp)
{
  struct gkyl_flash_multib_stat mst = gkyl_flash_multib_app_stat(app);
  const struct gkyl_flash_stat *mx = &mst.max, *av = &mst.avg;
  double ref = av->fwd_euler_tm;

  int num_ranks;
  gkyl_comm_get_size(app->comm, &num_ranks);

  gkyl_flash_multib_app_cout(app, fp, "Number of update calls: %d\n", mst.nup);
  gkyl_flash_multib_app_cout(app, fp, "Number of forward Euler calls: %d\n", mst.nfeuler);
  gkyl_flash_multib_app_cout(app, fp, "Number of failed RK stages: %d\n", mst.nfail);
  // Column headers start above the max and avg values printed by multib_print_tm.
  char header[64];
  snprintf(header, sizeof(header), "Timing over %d ranks:", num_ranks);
  gkyl_flash_multib_app_cout(app, fp, "%-33s%-13s%s\n", header, "Maximum", "Average");
  multib_print_tm(app, fp, "  - Initial conditions:", mx->init_tm, av->init_tm, -1.0);
  multib_print_tm(app, fp, "    * Kinetic species:", mx->init_species_tm, av->init_species_tm, -1.0);
  multib_print_tm(
    app, fp, "    * Fluid species:", mx->init_fluid_species_tm, av->init_fluid_species_tm, -1.0
  );
  multib_print_tm(app, fp, "    * Field:", mx->init_field_tm, av->init_field_tm, -1.0);
  multib_print_tm(app, fp, "  - Updates:", mx->total_tm, av->total_tm, -1.0);
  multib_print_tm(app, fp, "    * Forward Euler:", mx->fwd_euler_tm, av->fwd_euler_tm, av->total_tm);
  multib_print_tm(app, fp, "      ^ Field variables:", mx->field_vars_tm, av->field_vars_tm, ref);
  multib_print_tm(app, fp, "      ^ Kinetic moments:", mx->species_mom_tm, av->species_mom_tm, ref);
  multib_print_tm(
    app, fp, "      ^ Collision moments:", mx->species_coll_mom_tm, av->species_coll_mom_tm, ref
  );
  multib_print_tm(app, fp, "      ^ Kinetic-fluid coupling:", mx->coupling_tm, av->coupling_tm, ref);
  multib_print_tm(app, fp, "      ^ Kinetic RHS:", mx->species_rhs_tm, av->species_rhs_tm, ref);
  multib_print_tm(app, fp, "      ^ Collision RHS:", mx->species_coll_tm, av->species_coll_tm, ref);
  multib_print_tm(app, fp, "      ^ Fluid update:", mx->fluid_rhs_tm, av->fluid_rhs_tm, ref);
  multib_print_tm(app, fp, "      ^ Kinetic BCs:", mx->species_bc_tm, av->species_bc_tm, ref);
  multib_print_tm(
    app, fp, "      ^ Fluid BCs:", mx->fluid_species_bc_tm, av->fluid_species_bc_tm, ref
  );
  multib_print_tm(app, fp, "  - I/O:", mx->io_tm, av->io_tm, -1.0);
}

// Sync interpolated fluid momentum density at interblock boundaries.
void
flash_multib_sync_fluid_rhou(struct gkyl_flash_multib_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gkyl_array *rhou_blocks[app->num_local_blocks];
    for (int b = 0; b < app->num_local_blocks; ++b) {
      rhou_blocks[b] = app->block_apps[b]->species[i].fluid_rhou;
    }

    gkyl_multib_comm_conn_array_transfer(
      app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_conf->send,
      app->mbcc_sync_conf->recv, rhou_blocks, rhou_blocks
    );
  }
}

void
flash_multib_app_init_maxwellian_from_stored_moms(gkyl_flash_multib_app *app)
{
  int ns = app->num_species;
  struct gkyl_array *distf[ns * app->num_local_blocks];
  struct gkyl_array *fluid[ns * app->num_local_blocks];

  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_flash_app *sbapp = app->block_apps[b];
    for (int i = 0; i < ns; ++i) {
      struct flash_species *s = &sbapp->species[i];
      flash_species_calc_distf_from_moms(sbapp, s, s->init_dist_moms);
      distf[b * ns + i] = s->f;
      fluid[b * ns + i] = sbapp->fluid_species[i].fluid;
    }
  }

  // Physical BCs on each block, then one inter-block sync across all ranks.
  gkyl_flash_multib_app_apply_bc(app, app->tcurr, distf, fluid);
}

void
gkyl_flash_multib_app_init_maxwellian_from_moms(
  gkyl_flash_multib_app *app, struct gkyl_array *init_dist_moms[]
)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    gkyl_flash_app_set_init_dist_moms(app->block_apps[b], init_dist_moms[b]);
  }

  flash_multib_app_init_maxwellian_from_stored_moms(app);
}

struct gkyl_range
gkyl_flash_multib_app_get_fluid_conf_ext_range(gkyl_flash_multib_app *app, int blockID)
{
  return app->block_apps[blockID]->local_fluid_ext;
}

struct gkyl_range
gkyl_flash_multib_app_get_fluid_conf_range(gkyl_flash_multib_app *app, int blockID)
{
  return app->block_apps[blockID]->local_fluid;
}

int
gkyl_flash_multib_app_num_local_blocks(const gkyl_flash_multib_app *app)
{
  return app->num_local_blocks;
}

int
gkyl_flash_multib_app_local_block_id(const gkyl_flash_multib_app *app, int b)
{
  assert((b >= 0) && (b < app->num_local_blocks));
  return app->local_blocks[b];
}

void
gkyl_flash_multib_app_release(gkyl_flash_multib_app *mbapp)
{
  int num_blocks = gkyl_flash_block_geom_num_blocks(mbapp->block_geom);

  // Inter-block send/recv connections.
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_kin->send[b]);
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_kin->recv[b]);
  }
  gkyl_free(mbapp->mbcc_sync_kin->recv);
  gkyl_free(mbapp->mbcc_sync_kin->send);
  gkyl_free(mbapp->mbcc_sync_kin);

  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_conf->send[b]);
    gkyl_multib_comm_conn_release(mbapp->mbcc_sync_conf->recv[b]);
  }
  gkyl_free(mbapp->mbcc_sync_conf->recv);
  gkyl_free(mbapp->mbcc_sync_conf->send);
  gkyl_free(mbapp->mbcc_sync_conf);

  if (!mbapp->skip_fluid_species) {
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      gkyl_multib_comm_conn_release(mbapp->mbcc_sync_flu->send[b]);
      gkyl_multib_comm_conn_release(mbapp->mbcc_sync_flu->recv[b]);
    }
    gkyl_free(mbapp->mbcc_sync_flu->recv);
    gkyl_free(mbapp->mbcc_sync_flu->send);
    gkyl_free(mbapp->mbcc_sync_flu);
  }

  // Single-block apps.
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    gkyl_flash_app_release(mbapp->block_apps[b]);
  }
  gkyl_free(mbapp->block_apps);
  gkyl_free(mbapp->local_blocks);

  // Block communicators and decompositions (one per global block).
  for (int i = 0; i < num_blocks; ++i) {
    gkyl_comm_release(mbapp->block_comms[i]);
    gkyl_rect_decomp_release(mbapp->decomps_kin[i]);
    if (!mbapp->skip_fluid_species) {
      gkyl_rect_decomp_release(mbapp->decomps_flu[i]);
    }
  }
  gkyl_free(mbapp->block_comms);
  gkyl_free(mbapp->decomps_kin);
  gkyl_free(mbapp->decomps_flu);

  if (mbapp->decomp_type == GKYL_FLASH_MULTIB_DECOMP_RR) {
    gkyl_rrobin_decomp_release(mbapp->round_robin);
  } else if (mbapp->decomp_type == GKYL_FLASH_MULTIB_DECOMP_LINEAR) {
    gkyl_flash_decomp_release(mbapp->lin_decomp);
  }

  gkyl_block_topo_release(mbapp->topo);
  gkyl_flash_block_geom_release(mbapp->block_geom);
  gkyl_comm_release(mbapp->comm);

  gkyl_free(mbapp);
}