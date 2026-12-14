-- Noh's cylindrical implosion in a quadrant with the DG Euler solver (2x), the HLLC flux and the
-- characteristic slope limiter, the counterpart of moments/creg/rt_euler_noh_2d.c: W. F. Noh
-- (1987), "Errors for calculations of strong shocks using an artificial viscosity and an artificial
-- heat flux", Journal of Computational Physics 72 (1): 78-120, in the quadrant of Section 4.5 of R.
-- Liska and B. Wendroff (2003), "Comparison of several difference schemes on 1D and 2D test
-- problems for the Euler equations", SIAM Journal on Scientific Computing 25: 995-1017. A gas of
-- density 1 and pressure 1e-6 with gamma = 5/3 moves toward the origin at unit speed on [0, 1]^2;
-- the lower edges are reflecting walls and the upper ones copy; t_end = 0.6. Exact solution: a
-- shock at r = t/3 = 0.2, the gas at rest with density 16 behind it and density 1 + t/r ahead of
-- it. The copy edges are not the exact inflow: what they change moves inward at unit speed and
-- stays in x > 0.4 or y > 0.4 (derived: 1 - t_end), so the figures are taken in r < 0.35.
--
-- Figures of merit (serendipity p1, 128 x 128 cells, 540 steps): over the cells with centres in
-- r < 0.15 the density cell averages have the mean 16.06 and lie in [13.03, 18.85]; the shock,
-- where they fall through 10, is at r = 0.2152 along the rows of cells on the two walls and at
-- 0.2045 on the diagonal; over r < 0.35 they differ from the exact cell averages by 9.2% of their
-- mean (L1), and between r = 0.25 and 0.35 by up to 0.49. On the same cells, with one value per
-- cell instead of four, the finite-volume counterpart (HLLC flux) has the mean 15.44 in [13.69,
-- 16.42], the shock at 0.2062 on the wall y = 0, 0.2041 on the wall x = 0 and 0.2011 on the
-- diagonal, an L1 difference of 5.3% and up to 0.21 between r = 0.25 and 0.35. This Lua input
-- reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
rho0 = 1.0 -- Fluid mass density.
u0 = 1.0 -- Inward radial fluid speed.
p0 = 1.0e-6 -- Fluid pressure.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 128 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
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

      local r = math.sqrt(x * x + y * y)

      -- Uniform gas moving toward the origin.
      local rho = rho0
      local u = -u0 * x / r
      local v = -u0 * y / r
      local p = p0

      -- Set fluid mass density, momentum density and total energy density.
      return rho, rho * u, rho * v, 0.0, p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    end,

    limitFluid = true, -- Characteristic slope limiter.

    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcCopy } },
  },

  skipField = true,
}

vlasovApp:run()
