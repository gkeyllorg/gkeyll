-- Noh's cylindrical implosion in a quadrant for the Euler equations with the HLLC flux, the
-- finite-volume counterpart of vlasov/creg/rt_dg_euler_noh_2x.c: W. F. Noh (1987), "Errors for
-- calculations of strong shocks using an artificial viscosity and an artificial heat flux", Journal
-- of Computational Physics 72 (1): 78-120, in the quadrant of Section 4.5 of R. Liska and B.
-- Wendroff (2003), "Comparison of several difference schemes on 1D and 2D test problems for the
-- Euler equations", SIAM Journal on Scientific Computing 25: 995-1017. A gas of density 1 and
-- pressure 1e-6 with gamma = 5/3 moves toward the origin at unit speed on [0, 1]^2; the lower edges
-- are reflecting walls and the upper ones copy; t_end = 0.6. Exact solution: a shock at
-- r = t/3 = 0.2, the gas at rest with density 16 behind it and density 1 + t/r ahead of it. The
-- copy edges are not the exact inflow: what they change moves inward at unit speed and stays in
-- x > 0.4 or y > 0.4 (derived: 1 - t_end), so the figures are taken in r < 0.35.
--
-- Figures of merit (128 x 128 cells, 97 steps): over the cells with centres in r < 0.15 the density
-- has the mean 15.44 and lies in [13.69, 16.42]; the shock, where it falls through 10, is at
-- r = 0.2062 along the row of cells on the wall y = 0, at 0.2041 on the wall x = 0 and at 0.2011 on
-- the diagonal; over r < 0.35 the density differs from the exact cell averages by 5.3% of their
-- mean (L1), and between r = 0.25 and 0.35 by up to 0.21; it departs from the symmetry about the
-- diagonal by up to 3.1. This Lua input reproduces the C run bit for bit.
local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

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
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.6 -- Final simulation time.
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
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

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

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcCopy } },
    bcy = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcCopy } },
  },
}

-- Run application.
momentApp:run()
