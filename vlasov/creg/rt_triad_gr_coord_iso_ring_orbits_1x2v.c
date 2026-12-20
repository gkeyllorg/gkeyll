// Ring of bound orbits around a Schwarzschild black hole in isotropic coordinates (the rho and phi
// directions of the spherical chart, in the equatorial plane; the areal radius is r = rho psi^2
// with psi = 1 + M/(2 rho)), whose observers are at rest, so that the radial momenta of the orbits
// are symmetric about zero, through the GR triad Vlasov solver (1x2v, collisionless). f = sqrt(h)
// n0 exp(-(E - E_c(L))/T) exp(-(L - L_c)^2 / 2 sigma_L^2), with sqrt(h) the metric determinant that
// the triad distribution carries as a density in the tetrad momenta, E = -p_t and L = p_phi the
// integrals of motion, E_c(L) the energy of the circular orbit with angular momentum L and L_c that
// of the circular orbit at r = 10 M, T = 1e-3 (the epicyclic frequency there is 0.63 of the orbital
// one, so this energy spread already makes the ring two M wide) and sigma_L = 0.1, is an exact
// stationary state (the ring-orbits state of gkyl_gr_stationary, GKYL_GR_STATIONARY_RING_ORBITS),
// the relativistic analogue of the Newtonian ring test; its density profile must be unchanged after
// t = 50 M, a quarter of the orbital period, with absorbing walls at the areal radii r = 5 M and 15
// M (rho = 3.936 M and 13.983 M), beyond the pericentres and apocentres of the ring's eccentric
// edge orbits. Twin of rt_triad_gr_coord_ks_ring_orbits_1x2v (Kerr-Schild coordinates). Figures of
// merit (serendipity p2, 25 x 16 x 36 cells, 507 steps): at t = 50 M the density n = M0 / sqrt(h),
// sqrt(h) = psi^4 rho, differs from its initial projection by 7.0e-3 in relative L1 (int |n - n_0|
// drho / int n_0 drho) and by at most 1.6e-2 of the peak density (pointwise); mass and kinetic
// energy change by -7.7e-3 and -5.7e-3 as the eccentric edge orbits reach the absorbing walls.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ring_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double mass_bh; // Black hole mass M.
  double spin_bh; // Black hole spin a = J/M.
  double n0; // Amplitude of the distribution function.
  double r_c; // Radius of the central circular orbit.
  double T0; // Energy spread of the ring about the circular-orbit energy.
  double sigma_L; // Width of the Gaussian angular-momentum window.

  int Nr; // Cell count (configuration space: radial direction).
  int Nvr; // Cell count (velocity space: radial momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double r_min; // Inner radius of the domain (absorbing).
  double r_max; // Outer radius of the domain (absorbing).
  double pr_lo; // Lower boundary of the radial momentum domain (orbits have |p_r| below 0.05).
  double pr_hi; // Upper boundary of the radial momentum domain.
  double pphi_lo; // Lower boundary of the azimuthal momentum domain (L / r spans 0.27 to 0.7).
  double pphi_hi; // Upper boundary of the azimuthal momentum domain.
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct ring_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double mass_bh = 1.0; // Black hole mass M.
  double spin_bh = 0.0; // Black hole spin a = J/M.
  double n0 = 1.0; // Amplitude of the distribution function.
  double r_c = 10.0; // Radius of the central circular orbit.
  double T0 = 1.0e-3; // Energy spread of the ring about the circular-orbit energy.
  double sigma_L = 0.1; // Width of the Gaussian angular-momentum window.

  int Nr = 25; // Cell count (configuration space: radial direction).
  int Nvr = 16; // Cell count (velocity space: radial momentum).
  int Nvphi = 36; // Cell count (velocity space: azimuthal momentum).
  double rad_min = 5.0; // Areal radius of the inner edge.
  double rad_max = 15.0; // Areal radius of the outer edge.
  // Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
  double r_min = 0.5 * (rad_min - mass_bh + sqrt(rad_min * (rad_min - 2.0 * mass_bh))
                       ); // Inner radius (absorbing).
  double r_max = 0.5 * (rad_max - mass_bh + sqrt(rad_max * (rad_max - 2.0 * mass_bh))
                       ); // Outer radius (absorbing).
  double pr_lo =
    -0.25; // Lower boundary of the radial momentum domain (orbits have |p_r| below 0.05).
  double pr_hi = 0.25; // Upper boundary of the radial momentum domain.
  double pphi_lo =
    0.23; // Lower boundary of the azimuthal momentum domain (L / r spans 0.27 to 0.7).
  double pphi_hi = 0.72; // Upper boundary of the azimuthal momentum domain.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 50.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ring_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .n0 = n0,
    .r_c = r_c,
    .T0 = T0,
    .sigma_L = sigma_L,
    .Nr = Nr,
    .Nvr = Nvr,
    .Nvphi = Nvphi,
    .r_min = r_min,
    .r_max = r_max,
    .pr_lo = pr_lo,
    .pr_hi = pr_hi,
    .pphi_lo = pphi_lo,
    .pphi_hi = pphi_hi,
    .poly_order = poly_order,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .integrated_L2_f_calcs = integrated_L2_f_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

int
main(int argc, char **argv)
{
  struct gkyl_app_args app_args = parse_app_args(argc, argv);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Init(&argc, &argv);
  }
#endif

  if (app_args.trace_mem) {
    gkyl_cu_dev_mem_debug_set(true);
    gkyl_mem_debug_set(true);
  }

  struct ring_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NVR = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvr);
  int NVPHI = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvphi);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_TRIAD_GR,
    .lower = {ctx.pr_lo, ctx.pphi_lo},
    .upper = {ctx.pr_hi, ctx.pphi_hi},
    .cells = {NVR, NVPHI},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_GR_STATIONARY,
        .stationary =
          {
            .id = GKYL_GR_STATIONARY_RING_ORBITS,
            .ring_dens = ctx.n0,
            .ring_radius = ctx.r_c,
            .ring_temp = ctx.T0,
            .ring_width = ctx.sigma_L,
          },
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
  };

  // Spacetime: a black hole in isotropic coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, ctx.mass_bh, ctx.spin_bh / ctx.mass_bh, 0.0, 0.0, 0.0);

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {
    .cdim = 1,
    .vdim = 2,
    .lower = {ctx.r_min},
    .upper = {ctx.r_max},
    .cells = {NR},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .chart = GKYL_CHART_SPH,
        .coordinates = {0, 2},
        .topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}},
      },

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge,
          .mass = ctx.mass,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = neut,
        },
      },

    .skip_field = true,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_vlasov_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .integrated_L2_f_calcs = ctx.integrated_L2_f_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_vlasov_run_simulation(&run_inp);

  gkyl_vlasov_comms_release(comm);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}
