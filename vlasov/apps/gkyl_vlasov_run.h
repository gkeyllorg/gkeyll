#pragma once

#include <gkyl_vlasov.h>

// Time-stepping inputs of a Vlasov simulation.
struct gkyl_vlasov_time_stepping_inp {
  double t_end; // End time of the simulation.
  int num_frames; // Number of output frames, written every t_end/num_frames.
  int field_energy_calcs; // Number of field energy calculations over the run.
  int integrated_mom_calcs; // Number of integrated moment calculations over the run.
  int integrated_L2_f_calcs; // Number of calculations of the integrated L2 norm of f.
  double dt_failure_tol; // A time-step below dt_failure_tol times the first one counts as small.
  int num_failures_max; // Consecutive small time-steps after which the simulation aborts.
  bool is_restart; // Is this a restarted simulation?
  int restart_frame; // Frame to restart from.
  int num_steps; // Largest number of time-steps to take.
};

// Inputs of gkyl_vlasov_run_simulation.
struct gkyl_vlasov_run_inp {
  struct gkyl_vm app_inp; // App input.
  struct gkyl_vlasov_time_stepping_inp time_stepping; // Time-stepping inputs.
};

/**
 * Run a complete Vlasov simulation: create the app, apply the initial
 * conditions or read the restart frame, step to t_end (the last step lands
 * exactly on t_end) while writing frames and integrated diagnostics at their
 * cadences, print the statistics and release the app. A simulation that needs
 * a different time loop copies this function into its input file.
 *
 * @param inp Inputs of the simulation.
 * @return 0 on success; 1 if the restart frame cannot be read, an update fails
 *   or returns a time-step that is not positive and finite, or the time-step
 *   stays small for num_failures_max consecutive steps.
 */
int gkyl_vlasov_run_simulation(struct gkyl_vlasov_run_inp *inp);
