-- Shift pulse under the Gamma-driver for the first-order Bona-Masso vacuum Einstein equations with
-- 1+log slicing and the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift
-- speed to the gauge speed, so mu = 0.75 alpha, and eta = 0), a pure-gauge problem with an exact
-- solution: flat space in the coordinates of g_yy = g_zz = 2 and alpha = 0.3, uniform, so that mu =
-- 0.225, with a shift beta^x = b0 + f along x only, b0 = 0.1601 and f(x) = eps exp(-4 (x - 1.5)^2)
-- at t = 0, B_x^x = f' / 2. The metric, the lapse and the shift are advected along the shift by the
-- waves of the Roe flux, limited one by one (monotonized centered); here g_xx = 9 and D_xxx = 0, so
-- that the pulse splits into the two families of speeds -beta^x -+ sqrt(mu / g_xx). With s =
-- sqrt(mu / 9), F the primitive of f, and y(x, t) the solution of y = x + b0 t + (F(y + s t) - F(y
-- - s t)) / (2 s), the exact solution is beta^x = b0 + (f(u) + f(v)) / 2 and g_xx = 9 / j^2, with u
-- = y + s t, v = y - s t and j = 1 - (f(u) - f(v)) / (2 s). eps = -0.02, 2200 cells on the periodic
-- [0, 110], to t = 200. The state is [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
-- Figures of merit (2200 cells, 2789 steps) at t = 200, against the exact solution at the cell
-- centres, over 0 < x < 8, which holds the pulse of the family of speed -beta^x + sqrt(mu / g_xx),
-- nearly at rest: the RMS and the largest error of beta^x are 1.17e-5 and 6.68e-5 (|f| is at most
-- 1e-2 there), the RMS error of g_xx is 1.55e-3, and the RMS of B_x^x - d_x beta^x / 2 and of D_xxx
-- - d_x g_xx / 2, by centred differences of the cell averages, are 4.67e-5 and 6.40e-3; every other
-- component stays uniform to round-off. Lua twin of
-- creg/rt_vacuum_einstein_gamma_driver_shift_pulse.c.

local Moments = G0.Moments

-- Physical constants (using normalized code units).
lapse = 0.3 -- Lapse function.
metric_trans = 2.0 -- Metric components g_yy and g_zz.
shift_bg = 0.1601 -- Uniform part of the shift.
eps = -0.02 -- Amplitude of the perturbation of the shift.
x_pert = 1.5 -- Centre of the perturbation.
is_simple_wave = false -- Whether g_xx holds the data of a simple wave (else g_xx = 9).

-- Evolution parameters.
excision_threshold = 0.0 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.OnePlusLog -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Einstein -- Spacetime evolution system.
shift_condition = G0.SpacetimeShiftCondition.GammaDriver -- Spacetime shift condition.
shift_driver_c = 0.375 -- Square of the ratio of the shift speed to the gauge speed.
shift_driver_eta = 0.0 -- Damping rate of the Gamma-driver.

-- Derived physical quantities (using normalized code units).
mu = shift_driver_c * 2.0 * lapse -- Coefficient mu = c f(alpha) alpha^2, f = 2 / alpha.
shift_speed = math.sqrt(mu / 9.0) -- Shift speed sqrt(mu / 9) at g_xx = 9.

-- Simulation parameters.
Nx = 2200 -- Cell count (x-direction).
Lx = 110.0 -- Domain size (x-direction).
cfl_frac = 0.6 -- CFL coefficient.

t_end = 200.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  spacetime = Moments.Spacetime.new {
    evolve = true,
    excisionThreshold = excision_threshold,
    spacetimeSlicing = spacetime_slicing,
    spacetimeEvolution = spacetime_evolution,
    shiftCondition = shift_condition,
    shiftDriverC = shift_driver_c,
    shiftDriverEta = shift_driver_eta,
    rpType = "roe",

    init = function (t, xn)
      local x = xn[1]

      -- Perturbation of the shift and its derivative, at the periodic distance from its centre.
      local dist = x - x_pert - Lx * math.floor((x - x_pert) / Lx + 0.5)
      local pert = eps * math.exp(-4.0 * dist * dist)
      local pert_der = -8.0 * dist * pert

      local q = { }
      for i = 1, 64 do
        q[i] = 0.0
      end

      -- Metric g_xx, g_yy, g_zz and lapse.
      local wave_speed = shift_speed + pert
      q[1] = is_simple_wave and mu / (wave_speed * wave_speed) or 9.0
      q[5] = metric_trans
      q[9] = metric_trans
      q[10] = lapse

      -- D_xxx = d_x g_xx / 2.
      q[20] = is_simple_wave and -mu * pert_der / (wave_speed * wave_speed * wave_speed) or 0.0

      -- Shift beta^x and B_x^x = d_x beta^x / 2.
      q[53] = shift_bg + pert
      q[56] = 0.5 * pert_der

      return unpack(q)
    end,
  },
}

-- Run application.
momentApp:run()
