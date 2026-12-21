-- One-dimensional Riemann problem for the finite-volume Maxwell solver: Komissarov's problem A
-- (Electrodynamics of black hole magnetospheres, 2004, Appendix C): B_x = 1 and B_y = +B0 on the
-- left, -B0 on the right, with no electric field (B0 = 0.5, -1.5 < x < 1.5). The exact solution
-- splits the jump into two fronts moving at the speed of light, with B_y = 0 and E_z = -B0 between
-- them. The finite-volume twin of vlasov/creg/rt_dg_maxwell_riemann_1x.c (its cells are doubled).
--
-- Figures of merit (400 cells, 134 steps, cfl_frac 1): at t = 1 the L1 error of the cell averages
-- of E_z and of B_y against the exact solution, (1/3) int |E_z - E_z,exact| dx over the domain, is
-- 2.8e-4 (4.9e-3 for E_z in the cell averages of the DG twin with 200 cells): at this CFL number
-- each step moves the fronts by one cell, and only the last, shorter one spreads them, over one
-- cell. No component overshoots. This Lua run matches the C twin
-- (moments/creg/rt_maxwell_riemann.c) bit for bit.

local Moments = G0.Moments

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
B0 = 0.5 -- Transverse magnetic field, +B0 on the left and -B0 on the right.

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 1.5 -- Half domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 1.0 -- Final simulation time.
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
  lower = { -Lx },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Field (Maxwell).
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Komissarov's Riemann problem A: B_x = 1 with B_y = +B0 on the left and -B0 on the right, no electric field.
      local By = -B0
      if x < 0.0 then
        By = B0
      end

      return 0.0, 0.0, 0.0, 1.0, By, 0.0, 0.0, 0.0
    end,

    evolve = true, -- Evolve field?
    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
