-- Relativistic blast-wave interaction (the relativistic Woodward-Colella problem) with the DG SR
-- Euler solver (1x, polynomial order 1, vertex positivity limiter only), an ideal gas, gas_gamma =
-- 1.4, and the HLLC flux: rho = 1 at rest everywhere, p = 1000 (x < 0.1), 0.01 (0.1 < x < 0.9) and
-- 100 (x > 0.9), reflecting walls at x = 0 and 1, t = 0.43.
-- The walls conserve D and tau: the final frame keeps their totals at 1 and 275.02. With 400 cells
-- the largest density is 116.2, at x = 0.5162.
-- K. Wu & H. Tang (2015), "High-order accurate physical-constraints-preserving finite difference
-- WENO schemes for special relativistic hydrodynamics", J. Comput. Phys. 298, 539.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Ideal -- Equation of state.
gas_gamma = 1.4 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rho = 1.0 -- Rest-frame mass density.
pl = 1000.0 -- Pressure for x < x1.
pm = 0.01 -- Pressure for x1 < x < x2.
pr = 100.0 -- Pressure for x > x2.

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x1 = 0.1 -- Position of the left discontinuity.
x2 = 0.9 -- Position of the right discontinuity.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.43 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_euler = SrEuler.new { eos = eos, gasGamma = gas_gamma, vdim = vdim, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local p = pr
      if x < x1 then
        p = pl
      elseif x < x2 then
        p = pm
      end

      -- Conserved state [D, S_x, S_y, S_z, tau] of the gas at rest with the equation of state of
      -- the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
