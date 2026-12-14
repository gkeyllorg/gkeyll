-- 2D Blandford-Znajek magnetosphere problem for a rapidly-rotating (Kerr) black hole, for the general relativistic Maxwell equations.
-- Input parameters describe an in-plane monopole magnetic field surrounding a rapidly-rotating black hole.
-- Based on the perturbative analytical solution for force-free electrodynamics presented in the article:
-- R. D. Blandford and R. L. Znajek (1977), "Electromagnetic extraction of energy from Kerr black holes",
-- Monthly Notices of the Royal Astronomical Society, Volume 179 (3): 433-456.
-- https://academic.oup.com/mnras/article/179/3/433/962905
-- The state is sqrt(gamma) (D, B, phi, psi). Upwind flux of the Riemann problem in the frame of
-- each face.
-- Initial data: the in-plane monopole sqrt(gamma) (B^x, B^y) = B0 (x, y)/(x^2 + y^2) (the field of
-- a line source, divergence free in the plane) and D = 0.

local Moments = G0.Moments
local GRMaxwell = G0.Moments.Eq.GRMaxwell
local BlackHole = G0.Moments.Spacetime.BlackHole

-- Mathematical constants (dimensionless).

-- Physical constants (using normalized code units).
e_fact = 1.0 -- Factor of speed of light for electric field correction.
b_fact = 1.0 -- Factor of speed of light for magnetic field correction.

B0 = 1.0 -- Reference magnetic field strength.

-- Spacetime parameters (using geometric units).
mass = 1.0 -- Mass of the black hole.
spin = -0.999 -- Spin of the black hole.

pos_x = 0.0 -- Position of the black hole (x-direction).
pos_y = 0.0 -- Position of the black hole (y-direction).
pos_z = 0.0 -- Position of the black hole (z-direction).

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 256 -- Cell count (y-direction).
Lx = 10.0 -- Domain size (x-direction).
Ly = 10.0 -- Domain size (y-direction).
cfl_frac = 0.8 -- CFL coefficient.


t_end = 50.0 -- Final simulation time.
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
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new {
      mass = mass,
      spin = spin,
      posX = pos_x,
      posY = pos_y,
      posZ = pos_z
    },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Field.
  field = Moments.Species.new {
    equation = GRMaxwell.new {
      elcErrorSpeedFactor = e_fact,
      mgnErrorSpeedFactor = b_fact,
      rpType = "roe"
    },
  
    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local spatial_det = BlackHole.spatialMetricDeterminant(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local in_excision_region = BlackHole.excisionRegion(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)

      local Dx = 0.0 -- Total electric field (x-direction).
      local Dy = 0.0 -- Total electric field (y-direction).
      local Dz = 0.0 -- Total electric field (z-direction).

      -- In-plane monopole: sqrt(gamma) (B^x, B^y) = B0 (x, y) / (x^2 + y^2).
      local rho_sq = (x * x) + (y * y)
      local Bx = B0 * x / rho_sq -- Densitised magnetic field (x-direction).
      local By = B0 * y / rho_sq -- Densitised magnetic field (y-direction).
      local Bz = 0.0 -- Densitised magnetic field (z-direction).

      -- The state is sqrt(gamma) (D, B, phi, psi); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local sqrt_det = math.sqrt(spatial_det)
      return sqrt_det * Dx, sqrt_det * Dy, sqrt_det * Dz, Bx, By, Bz, 0.0, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
