 // Initialize a Kappa distribution through the Vlasov app (1x1v, serendipity p2).
// CPU, uniform grids, no field, no collisions, and no moment correction.

#include <gkyl_null_comm.h>
#include <gkyl_vlasov.h>

struct kappa_ctx {
  double density;
  double drift;
  double temperature;
};

static void
eval_density(double t, const double *xn, double *fout, void *ctx)
{
  const struct kappa_ctx *params = ctx;
  fout[0] = params->density;
}

static void
eval_drift(double t, const double *xn, double *fout, void *ctx)
{
  const struct kappa_ctx *params = ctx;
  fout[0] = params->drift;
}

static void
eval_temperature(double t, const double *xn, double *fout, void *ctx)
{
  const struct kappa_ctx *params = ctx;
  fout[0] = params->temperature;
}

int
main(int argc, char **argv)
{
  struct kappa_ctx ctx = {
    .density = 1.0,
    .drift = 0.5,
    .temperature = 1.0,
  };

  double param[] = {7.0};

  struct gkyl_comm *comm =
    gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
      .use_gpu = false,
    });

  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-16.0},
    .upper = {16.0},
    .cells = {128},

    .num_init = 1,
    .projection[0] = {
      .proj_id = GKYL_PROJ_VLASOV_DIST,
      .quad_type = GKYL_GAUSS_QUAD,
      .dist_id = GKYL_DIST_TYPE_KAPPA,
      .param = param,

      .density = eval_density,
      .ctx_density = &ctx,
      .V_drift = eval_drift,
      .ctx_V_drift = &ctx,
      .temp = eval_temperature,
      .ctx_temp = &ctx,

      .correct_all_moms = true,
      .iter_eps = 1e-10,
      .max_iter = 100,
      .use_last_converged = false,
    },

    .num_diag_moments = 3,
    .diag_moments = {
      GKYL_F_MOMENT_M0,
      GKYL_F_MOMENT_M1,
      GKYL_F_MOMENT_M2,
    },
  };

  struct gkyl_vm app_inp = {
    .name = "rt_vlasov_kappa_1x1v_p2",
    .cdim = 1,
    .vdim = 1,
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