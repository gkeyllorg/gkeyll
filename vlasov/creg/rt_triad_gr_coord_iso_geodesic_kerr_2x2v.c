// Circular geodesic of a phase-space blob around a Kerr black hole with spin a = 0.8 M (prograde
// orbit) in quasi-isotropic coordinates (the rho and phi directions of the spherical chart, in the
// equatorial plane; the Boyer-Lindquist radius is r = rho (1 + (M + a)/(2 rho)) (1 + (M - a)/(2
// rho))) through the GR triad Vlasov solver (2x2v, collisionless). The blob starts at r0 = 8 M with
// the tetrad momenta of the prograde circular orbit (Boyer-Lindquist E and L; the observers of
// these coordinates see no radial momentum, and the azimuthal one is L / sqrt(g_phiphi)) at the
// centre of the momentum grid, so its density centroid must stay at the radius rho0 = 6.9871 of r0
// and advance in phi at the orbital frequency Omega = sqrt(M) / (r0^(3/2) + a sqrt(M)) over t = 25
// M; the Kerr and Schwarzschild frequencies differ by 3.5 percent. Twin of
// rt_triad_gr_coord_ks_geodesic_kerr_2x2v (Kerr-Schild coordinates). Figures of merit (serendipity
// p2, 12 x 24 x 6 x 6 cells, 118 steps): at t = 25 M the number-weighted density centroid (int x M0
// drho dphi / int M0 drho dphi, cells 0.334 in rho and 0.262 in phi) is at (rho, phi) = (6.9876,
// 4.2101) against the exact (6.9871, 4.2087) after Omega t = 1.067 rad, i.e. within 0.002 cells in
// rho and 0.006 cells in phi; the integrated M0 changes by 9.2e-4 through the absorbing walls.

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

struct geodesic_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double mass_bh; // Black hole mass M.
  double spin_bh; // Black hole spin a = J/M.
  double r0; // Orbit radius (Boyer-Lindquist).
  double rho0; // Quasi-isotropic radius of the orbit.
  double phi0; // Initial azimuth of the blob.

  double v_c; // Orbital velocity parameter sqrt(M / r0).
  double E_c; // Specific energy of the prograde circular orbit (Boyer-Lindquist).
  double L_c; // Specific angular momentum of the circular orbit.
  double g_pp; // Metric component g_phiphi at r0 (equator).
  double pr0; // Tetrad momentum p_r of the orbit.
  double pphi0; // Tetrad momentum p_phi of the orbit.
  double omega_orb; // Orbital angular frequency dphi/dt of the circular orbit.

  int Nr; // Cell count (configuration space: radial direction).
  int Nphi; // Cell count (configuration space: azimuthal direction).
  int Nvr; // Cell count (velocity space: radial momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double r_min; // Inner radius of the domain.
  double r_max; // Outer radius of the domain.
  double pr_lo; // Lower boundary of the radial momentum domain.
  double pr_hi; // Upper boundary of the radial momentum domain.
  double pphi_lo; // Lower boundary of the azimuthal momentum domain.
  double pphi_hi; // Upper boundary of the azimuthal momentum domain.
  double sigma_r; // Blob width in r (half a cell).
  double sigma_phi; // Blob width in phi (half a cell).
  double sigma_pr; // Blob width in p_r (a quarter cell).
  double sigma_pphi; // Blob width in p_phi (a quarter cell).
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

struct geodesic_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double mass_bh = 1.0; // Black hole mass M.
  double spin_bh = 0.8; // Black hole spin a = J/M.
  double r0 = 8.0; // Orbit radius (Boyer-Lindquist).
  // Quasi-isotropic radius of the Boyer-Lindquist radius r: (r - M + sqrt(r^2 - 2 M r + a^2)) / 2.
  double rho0 = 0.5 * (r0 - mass_bh + sqrt(r0 * (r0 - 2.0 * mass_bh) + spin_bh * spin_bh));
  double phi0 = M_PI; // Initial azimuth of the blob.

  double v_c = sqrt(mass_bh / r0); // Orbital velocity parameter sqrt(M / r0).
  double E_c = (1.0 - (2.0 * v_c * v_c) + (spin_bh * v_c * v_c * v_c)) /
               sqrt(
                 1.0 - (3.0 * v_c * v_c) + (2.0 * spin_bh * v_c * v_c * v_c)
               ); // Specific energy of the prograde circular orbit (Boyer-Lindquist).
  double L_c =
    sqrt(mass_bh * r0) *
    (1.0 - (2.0 * spin_bh * v_c * v_c * v_c) + (spin_bh * spin_bh * v_c * v_c * v_c * v_c)) /
    sqrt(
      1.0 - (3.0 * v_c * v_c) + (2.0 * spin_bh * v_c * v_c * v_c)
    ); // Specific angular momentum of the circular orbit.
  double g_pp =
    (r0 * r0) + (spin_bh * spin_bh) +
    (2.0 * mass_bh * spin_bh * spin_bh / r0); // Boyer-Lindquist metric component g_phiphi at r0.
  double pr0 = 0.0; // Tetrad momentum p_r of the orbit: none for these observers.
  double pphi0 = L_c / sqrt(g_pp); // Tetrad momentum p_phi of the orbit.
  double omega_orb = sqrt(mass_bh) / ((r0 * sqrt(r0)) + (spin_bh * sqrt(mass_bh))
                                     ); // Orbital angular frequency dphi/dt of the circular orbit.

  int Nr = 12; // Cell count (configuration space: radial direction).
  int Nphi = 24; // Cell count (configuration space: azimuthal direction).
  int Nvr = 6; // Cell count (velocity space: radial momentum).
  int Nvphi = 6; // Cell count (velocity space: azimuthal momentum).
  double rad_min = 6.0; // Boyer-Lindquist radius of the inner edge.
  double rad_max = 10.0; // Boyer-Lindquist radius of the outer edge.
  double r_min =
    0.5 * (rad_min - mass_bh + sqrt(rad_min * (rad_min - 2.0 * mass_bh) + spin_bh * spin_bh)
          ); // Inner radius of the domain.
  double r_max =
    0.5 * (rad_max - mass_bh + sqrt(rad_max * (rad_max - 2.0 * mass_bh) + spin_bh * spin_bh)
          ); // Outer radius of the domain.
  double pr_lo = pr0 - 0.2; // Lower boundary of the radial momentum domain.
  double pr_hi = pr0 + 0.2; // Upper boundary of the radial momentum domain.
  double pphi_lo = pphi0 - 0.15; // Lower boundary of the azimuthal momentum domain.
  double pphi_hi = pphi0 + 0.15; // Upper boundary of the azimuthal momentum domain.
  double sigma_r = (r_max - r_min) / (2.0 * Nr); // Blob width in r (half a cell).
  double sigma_phi = 2.0 * M_PI / (2.0 * Nphi); // Blob width in phi (half a cell).
  double sigma_pr = (pr_hi - pr_lo) / (4.0 * Nvr); // Blob width in p_r (a quarter cell).
  double sigma_pphi = (pphi_hi - pphi_lo) / (4.0 * Nvphi); // Blob width in p_phi (a quarter cell).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 25.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct geodesic_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .r0 = r0,
    .rho0 = rho0,
    .phi0 = phi0,
    .v_c = v_c,
    .E_c = E_c,
    .L_c = L_c,
    .g_pp = g_pp,
    .pr0 = pr0,
    .pphi0 = pphi0,
    .omega_orb = omega_orb,
    .Nr = Nr,
    .Nphi = Nphi,
    .Nvr = Nvr,
    .Nvphi = Nvphi,
    .r_min = r_min,
    .r_max = r_max,
    .pr_lo = pr_lo,
    .pr_hi = pr_hi,
    .pphi_lo = pphi_lo,
    .pphi_hi = pphi_hi,
    .sigma_r = sigma_r,
    .sigma_phi = sigma_phi,
    .sigma_pr = sigma_pr,
    .sigma_pphi = sigma_pphi,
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

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct geodesic_ctx *app = ctx;
  double r = xn[0], phi = xn[1], p_r = xn[2], p_phi = xn[3];

  // Gaussian blob in phase space centred on the circular orbit (rho0, phi0, pr0, pphi0).
  double dr = (r - app->rho0) / app->sigma_r, dphi = (phi - app->phi0) / app->sigma_phi;
  double dpr = (p_r - app->pr0) / app->sigma_pr, dpphi = (p_phi - app->pphi0) / app->sigma_pphi;
  fout[0] = exp(-0.5 * ((dr * dr) + (dphi * dphi) + (dpr * dpr) + (dpphi * dpphi)));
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

  struct geodesic_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NPHI = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nphi);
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
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalInit, .ctx_func = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
  };

  // Spacetime: a black hole in quasi-isotropic coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, ctx.mass_bh, ctx.spin_bh / ctx.mass_bh, 0.0, 0.0, 0.0);

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {
    .cdim = 2,
    .vdim = 2,
    .lower = {ctx.r_min, 0.0},
    .upper = {ctx.r_max, 2.0 * M_PI},
    .cells = {NR, NPHI},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .chart = GKYL_CHART_SPH,
        .coordinates = {0, 2},
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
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

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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
