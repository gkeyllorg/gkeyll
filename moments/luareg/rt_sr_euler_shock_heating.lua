-- Shock heating (Wu & Tang 2015) for the special relativistic Euler equations with the
-- finite-volume solver, an ideal gas, gas_gamma = 4/3, and the HLLC flux: a cold gas (rho = 1, p =
-- 10^-4/3) moving at v_x = 1 - 10^-10 (W = 7.071 x 10^4) onto a reflecting wall at x = 1, t = 2.
-- Exact: the reflected shock moves at -0.33333 and leaves the gas at rest with D = 2.828457 x 10^5.
-- The finite-volume twin of vlasov/creg/rt_dg_sr_euler_shock_heating_1x.c. K. Wu & H. Tang (2015),
-- "High-order accurate physical-constraints-preserving finite difference WENO schemes for special
-- relativistic hydrodynamics", J. Comput. Phys. 298, 539.
--
-- Figures of merit (200 cells, 445 steps): L1 differences of D, S_x and tau, over their mean
-- magnitudes, against this test at 16 times the cells, averaged to the 100 cells of the DG twin:
-- 1.3e-2, 1.4e-2 and 2.7e-3 (2.1e-3, 1.7e-2 and 1.5e-3 there); the largest D is 3.0 x 10^5. The
-- inflow is admissible by a relative margin of 2 x 10^-14 only, and 1135 cells take the low-order
-- flux over the run. This Lua run matches the C twin (moments/creg/rt_sr_euler_shock_heating.c) bit
-- for bit.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Ideal -- Equation of state.
gas_gamma = 4.0 / 3.0 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rhol = 1.0 -- Left rest-frame mass density.
pl = 1.0e-4 / 3.0 -- Left pressure.
vxl = 1.0 - 1.0e-10 -- Left velocity (x-direction).
vyl = 0.0 -- Left velocity (y-direction).

rhor = 1.0 -- Right rest-frame mass density.
pr = 1.0e-4 / 3.0 -- Right pressure.
vxr = 1.0 - 1.0e-10 -- Right velocity (x-direction).
vyr = 0.0 -- Right velocity (y-direction).

-- Simulation parameters.
Nx = 200 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x0 = 1.0 -- Initial position of the discontinuity.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 2.0 -- Final simulation time.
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

      local rho, p, vx, vy = rhor, pr, vxr, vyr
      if x < x0 then
        rho, p, vx, vy = rhol, pl, vxl, vyl
      end

      local W = 1.0 / math.sqrt((1.0 - vx) * (1.0 + vx) - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcReflect } } -- Copy (lower) and reflecting wall (upper) boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
