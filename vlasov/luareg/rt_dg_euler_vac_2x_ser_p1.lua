-- Expansion of a gas away from the two walls of a corner with the DG Euler solver (2x) and the HLLC
-- flux, the counterpart of moments/creg/rt_euler_vac_2d.c; the flow has no shock and the test runs
-- without the slope limiter. Density 1 and pressure 0.4 with gamma = 1.4 moving at the velocity
-- u = v = 2 on [0, 1]^2, with reflecting walls on the lower edges and copy on the upper ones, to
-- t = 0.15: normal to each wall these are the states of vlasov/creg/rt_dg_euler_vac_1x.c (the 123
-- problem of E. F. Toro; see there). Beyond the reach of the corner, x > (u + c_s) t = 0.41
-- (derived), the exact solution along y is the right half of that Riemann problem with the wall at
-- its centre, where the density is 0.02185 and the pressure 1.89e-3. The corner is the near-vacuum
-- point.
--
-- Figures of merit (serendipity p1, 128 x 128 cells, 355 steps): in the columns of cells with
-- x > 0.5, L1 errors of the cell averages against the exact solution of 0.40% (density, of the mean
-- density), 0.32% (velocity normal to the wall, of the largest |v| + c_s) and 0.45% (pressure, of
-- the mean pressure); the cells on the wall there have the density 0.0197 and the pressure 3.9e-3;
-- the corner cell has the density 1.25e-4 and the pressure 9.8e-6; the density cell averages lie in
-- [1.21e-4, 1.023] and are symmetric about the diagonal to round-off (below 5e-14). On the same
-- cells, with one value per cell instead of four, the finite-volume counterpart (HLLC flux) has L1
-- errors of 0.34%, 0.49% and 0.65%, wall cells of density 0.0220 and pressure 5.3e-3, a corner cell
-- of density 3.1e-4 and pressure 2.9e-5, and departs from the diagonal symmetry by up to 7.0e-4.
-- This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
u0 = 2.0 -- Fluid velocity (x-direction).
v0 = 2.0 -- Fluid velocity (y-direction).
p0 = 0.4 -- Fluid pressure.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 128 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.15 -- Final simulation time.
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
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      -- Uniform gas moving away from the two walls.
      local rho = rho0
      local u = u0
      local v = v0
      local p = p0

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, rho * v, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
