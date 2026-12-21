-- Relativistic blast-wave interaction (the relativistic Woodward-Colella problem) for the special
-- relativistic Euler equations with the finite-volume solver, an ideal gas, gas_gamma = 1.4, and
-- the HLLC flux: rho = 1 at rest everywhere, p = 1000 (x < 0.1), 0.01 (0.1 < x < 0.9) and 100 (x >
-- 0.9), reflecting walls at x = 0 and 1, t = 0.43. The finite-volume twin of
-- vlasov/creg/rt_dg_sr_euler_blast_interaction_1x.c. K. Wu & H. Tang (2015), "High-order accurate
-- physical-constraints-preserving finite difference WENO schemes for special relativistic
-- hydrodynamics", J. Comput. Phys. 298, 539.
--
-- Figures of merit (800 cells, 363 steps): L1 differences of D, S_x and tau, over their mean
-- magnitudes, against this test at 16 times the cells, averaged to the 400 cells of the DG twin:
-- 1.2e-1, 6.4e-3 and 7.4e-3 (1.6e-1, 8.3e-3 and 7.4e-3 there): D is that of a shell a few cells
-- wide. The totals of D and tau change by less than 2e-14 of their initial values; 7 cells take the
-- low-order flux over the run. This Lua run matches the C twin
-- (moments/creg/rt_sr_euler_blast_interaction.c) bit for bit.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Ideal -- Equation of state.
gas_gamma = 1.4 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rho = 1.0 -- Rest-frame mass density.
pl = 1000.0 -- Pressure for x < x1.
pm = 0.01 -- Pressure for x1 < x < x2.
pr = 100.0 -- Pressure for x > x2.

-- Simulation parameters.
Nx = 800 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x1 = 0.1 -- Position of the left discontinuity.
x2 = 0.9 -- Position of the right discontinuity.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.43 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_euler = SrEuler.new { eos = eos, gasGamma = gas_gamma, vdim = vdim, rpType = G0.SrEulerRP.HLLC }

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

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  sr_euler = Moments.Species.new {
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

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object: the gas is at rest.
      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } } -- Reflecting walls (x-direction).
  }
}

-- Run application.
momentApp:run()
