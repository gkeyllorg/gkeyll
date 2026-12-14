// Initialize a multi-temperature Maxwellian through the Vlasov app (1x2v, serendipity p2).
// CPU, uniform grids, no field, no collisions, and moment correction.

#include <gkyl_null_comm.h>
#include <gkyl_vlasov.h>

struct multi_temp_max_ctx {
  double density;
  double drift[2];
  double temperature[2];
};

static void
eval_moments(double t, const double *xn, double *fout, void *ctx)
{
  const struct multi_temp_max_ctx *params = ctx;
  fout[0] = params->density;
  fout[1] = params->drift[0];
  fout[2] = params->drift[1];
  fout[3] = params->temperature[0]; // T_x/m, since this input uses mass = 1.
  fout[4] = params->temperature[1]; // T_y/m, since this input uses mass = 1.
}

int
main(int argc, char **argv)
{
  struct multi_temp_max_ctx ctx = {
    .density = 1.0,
    .drift = {0.5, -0.25},
    .temperature = {1.0, 2.0},
  };

  struct gkyl_comm *comm =
    gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
      .use_gpu = false,
    });

  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-12.0, -12.0},
    .upper = {12.0, 12.0},
    .cells = {64, 64},

    .num_init = 1,
    .projection[0] = {
      .proj_id = GKYL_PROJ_VLASOV_DIST,
      .quad_type = GKYL_GAUSS_QUAD,
      .dist_id = GKYL_DIST_TYPE_MULTI_TEMP_MAX,
      .param = NULL,

      .moments = eval_moments,
      .ctx_moments = &ctx,

      .correct_all_moms = true,
      .iter_eps = 1e-10,
      .max_iter = 100,
      .use_last_converged = false,
    },

    .num_diag_moments = 4,
    .diag_moments = {
      GKYL_F_MOMENT_M0,
      GKYL_F_MOMENT_M1,
      GKYL_F_MOMENT_M2,
      GKYL_F_MOMENT_M2IJ,
    },
  };

  struct gkyl_vm app_inp = {
    .name = "rt_vlasov_multi_temp_max_1x2v_p2",
    .cdim = 1,
    .vdim = 2,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {2},
    .poly_order = 2,
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,

    .num_periodic_dir = 1,
    .periodic_dirs = {0},

    .num_species = 1,
    .species = {
      {
        .name = "elc",
        .charge = -1.0,
        .mass = 1.0,
        .type = GKYL_SPECIES_VLASOV,
        .kinetic = elc,
      },
    },

    .skip_field = true,
    .parallelism = {
      .use_gpu = false,
      .cuts = {1},
      .comm = comm,
    },
  };

  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&app_inp);

  gkyl_vlasov_app_apply_ic(app, 0.0);
  gkyl_vlasov_app_write(app, 0.0, 0);
  gkyl_vlasov_app_write_mom(app, 0.0, 0);

  gkyl_vlasov_app_release(app);
  gkyl_comm_release(comm);

  return 0;
}