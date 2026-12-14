-- Noh's cylindrical implosion in the cylindrical chart of flat space with the DG Euler solver (1x),
-- the HLLC flux and the characteristic slope limiter: the problem of rt_dg_euler_noh_2x (W. F. Noh
-- (1987), "Errors for calculations of strong shocks using an artificial viscosity and an artificial
-- heat flux", Journal of Computational Physics 72 (1): 78-120) with the radius as the coordinate of
-- the grid. The chart (geometry) has the coordinates (r, z, phi); the state is [rho, S_r, S_z,
-- S_phi, E] with the momentum covariant, evolved with the volume element r; the initial condition
-- and the output hold the state times r (the primitive variables are written without it). A gas of
-- density 1 with gamma = 5/3 and the pressure 1e-6 of rt_dg_euler_noh_2x moves toward the axis at
-- unit speed on r < 1; the edge r = 0 is the axis and the outer edge copies; t_end = 0.6. Exact
-- solution: a shock at r = (gamma - 1) t / 2 = 0.2, the gas at rest with density ((gamma + 1) /
-- (gamma - 1))^2 = 16 and pressure 16/3 behind it and density 1 + t/r ahead of it. The copy edge is
-- not the exact inflow: what it changes moves inward at unit speed and stays in r > 0.4 (derived: 1
-- - t_end), so the figures are taken in r < 0.35.
--
-- Figures of merit (serendipity p1, 128 cells, 290 steps), a cell average of the state being the
-- integral of the written expansion over the cell, over the volume of the cell, and one of a
-- primitive variable the same with the volume element r: over the cells with centres in r < 0.15
-- the density cell averages have the mean 15.75 and lie in [13.77, 16.64], except in the two cells
-- next to the axis, which have 36.80 and 25.43 at the pressure 5.290; the shock, where they fall
-- through 10, is at r = 0.2022; over r < 0.35 they differ from the exact cell averages by 2.6% of
-- their mean (L1, weighted with the cell volumes), and between r = 0.25 and 0.35 by up to 6.0e-5.
-- The Cartesian quadrant run rt_dg_euler_noh_2x (128 x 128 cells) has the mean 16.06 in [13.03,
-- 18.85], the shock at 0.2152 along its walls and 0.2045 on its diagonal, an L1 difference of 9.2%
-- and up to 0.49 between r = 0.25 and 0.35. This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
u0 = 1.0 -- Inward radial fluid speed.
p0 = 1.0e-6 -- Fluid pressure.

-- Simulation parameters.
Nr = 128 -- Cell count (radial direction).
Lr = 1.0 -- Domain size (radial direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.6 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lr },
  cells = { Nr },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Chart of flat space: cylindrical, with the grid in r.
    chart = "cylindrical",

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Physical }, -- r-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local r = xn[1]

      -- Uniform gas moving toward the axis at the speed u0.
      local rho = rho0
      local ur = -u0
      local p = p0

      local vol = r -- Volume element of the chart.

      -- Set the state times the volume element of the chart: fluid mass density, covariant momentum
      -- density and total energy density.
      return vol * rho, vol * rho * ur, 0.0, 0.0, vol * (p / (gas_gamma - 1.0) + 0.5 * rho * ur * ur)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
