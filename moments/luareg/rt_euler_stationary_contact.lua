-- Strong shock with a stationary contact for the Euler equations with the finite-volume solver, the
-- HLLC flux: density 1 moving at -18.281207 with gamma = 5/3, with pressure 1000 left of x = 0.8
-- and 0.01 right of it, to t = 0.012 (the left half of the Woodward-Colella blast wave in the frame
-- in which its contact is at rest). A rarefaction moves to the left, a Mach 189 shock to the right
-- and the contact stays at x = 0.8. The finite-volume twin of
-- vlasov/creg/rt_dg_euler_stationary_contact_1x.c.
--
-- Figures of merit (200 cells, 158 steps): L1 differences of rho, rho u and E, over their mean
-- magnitudes, against this test at 16 times the cells, averaged to the 100 cells of the DG twin:
-- 8.4e-3, 1.1e-2 and 4.5e-3 (1.5e-2, 2.8e-2 and 8.7e-3 there); the density lies in [0.609, 4.00]
-- (exact 0.6157 and 3.9997 at the contact). This Lua run matches the C twin
-- (moments/creg/rt_euler_stationary_contact.c) to round-off.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rhol = 1.0 -- Left fluid mass density.
ul = -18.281207 -- Left fluid velocity.
pl = 1000.0 -- Left fluid pressure.

rhor = 1.0 -- Right fluid mass density.
ur = -18.281207 -- Right fluid velocity.
pr = 0.01 -- Right fluid pressure.

-- Simulation parameters.
Nx = 200 -- Cell count (x-direction).
x_min = 0.0 -- Lower domain boundary (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x_loc = 0.8 -- Interface of the two states.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.012 -- Final simulation time.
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
  lower = { x_min },
  upper = { x_min + Lx },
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

  -- Fluid.
  euler = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho = 0.0
      local u = 0.0
      local p = 0.0

      if x < x_loc then
        rho = rhol -- Fluid mass density (left).
        u = ul -- Fluid velocity (left).
        p = pl -- Fluid pressure (left).
      else
        rho = rhor -- Fluid mass density (right).
        u = ur -- Fluid velocity (right).
        p = pr -- Fluid pressure (right).
      end

      -- Fluid mass density, momentum density and total energy density.
      return rho, rho * u, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * u * u
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
