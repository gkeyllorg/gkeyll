-- Sedov point blast in a quadrant for the Euler equations with the HLLC flux, the finite-volume
-- counterpart of vlasov/creg/rt_dg_euler_sedov_2x.c: the Sedov problem of Section 4.2 of X. Zhang
-- and C.-W. Shu (2010), "On positivity-preserving high order discontinuous Galerkin schemes for
-- compressible Euler equations on rectangular meshes", Journal of Computational Physics 229:
-- 8918-8934. A gas at rest with density 1 and gamma = 1.4 fills [0, 1.1]^2; the cell at the origin
-- holds the energy 0.244816, a quarter of the blast energy E = 0.979264 of the full plane, as
-- internal energy, so its energy density is 0.244816 / (dx dy); the lower edges are reflecting
-- walls and the upper ones copy; t_end = 1 (their Fig. 4.2). The ambient pressure is 1e-12 (Zhang
-- and Shu set the ambient total energy to 1e-12). The exact solution is the cylindrical similarity
-- solution: a shock with the density jump (gamma + 1) / (gamma - 1) = 6 at R = (E t^2 / (alpha
-- rho0))^(1/4) = 0.9988, with alpha = 0.9840 (Table 4 of J. R. Kamm and F. X. Timmes (2007), "On
-- efficient generation of numerically robust Sedov solutions", Los Alamos report LA-UR-07-2849).
--
-- Figures of merit (100 x 100 cells, 1183 steps): the shock, where the density falls through 3.5,
-- is at r = 0.9968 along the row of cells on the wall y = 0, at 1.0053 on the wall x = 0 and at
-- 1.0036 on the diagonal; the largest density is 5.044; the density differs from the cell averages
-- of the similarity solution by 7.1% of the mean density (L1) and departs from the symmetry about
-- the diagonal by up to 1.39; mass and energy change by less than 2e-14 of their initial values.
-- This Lua input reproduces the C run bit for bit.
local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Ambient fluid mass density.
p0 = 1.0e-12 -- Ambient fluid pressure.
E_blast = 0.244816 -- Energy deposited in the corner cell.

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Ny = 100 -- Cell count (y-direction).
Lx = 1.1 -- Domain size (x-direction).
Ly = 1.1 -- Domain size (y-direction).
cfl_frac = 0.9 -- CFL coefficient.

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

      -- Cell size.
      local dx = Lx / Nx
      local dy = Ly / Ny

      -- Ambient gas at rest; the corner cell holds the blast energy as internal energy.
      local rho = rho0
      local u = 0.0
      local v = 0.0
      local p = p0
      if x < dx and y < dy then
        p = (gas_gamma - 1.0) * E_blast / (dx * dy)
      end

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
