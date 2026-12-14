-- 1D current sheet Riemann problem for the general relativistic Maxwell equations.
-- Input parameters taken from the initial conditions in Section C3.2 (current sheet), from the article:
-- S. S. Komissarov (2004), "Electrodynamics of black hole magnetospheres",
-- Monthly Notices of the Royal Astronomical Society, Volume 350 (2): 427-448.
-- https://arxiv.org/abs/astro-ph/0402403
-- The state is sqrt(gamma) (D, B, phi, psi). Upwind flux of the Riemann problem in the frame of
-- each face.

local Moments = G0.Moments
local GRMaxwell = G0.Moments.Eq.GRMaxwell
local Minkowski = G0.Moments.Spacetime.Minkowski

-- Physical constants (using normalized code units).
e_fact = 1.0 -- Factor of speed of light for electric field correction.
b_fact = 1.0 -- Factor of speed of light for magnetic field correction.

Bx = 1.0 -- Total magnetic field (x-direction).
Bz = 0.0 -- Total magnetic field (z-direction).
Dx = 0.0 -- Total electric field (x-direction).
Dy = 0.0 -- Total electric field (y-direction).
Dz = 0.0 -- Total electric field (z-direction).

B0 = 0.5 -- Reference magnetic field strength.

-- Derived physical quantities (using normalized code units).
By_l = B0 -- Left magnetic field strength (y-direction).
By_r = -B0 -- Right magnetic field strength (z-direction).

-- Simulation parameters.
Nx = 100 -- Cell count (x-direction).
Lx = 3.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.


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
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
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

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.Minkowski.new { },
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
      local x = xn[1]

      local By = 0.0

      if x < 0.0 then
        By = By_l -- Left total magnetic field (y-direction).
      else
        By = By_r -- Right total magnetic field (y-direction).
      end

      local spatial_det = Minkowski.spatialMetricDeterminant(0.0, x, 0.0, 0.0)
      local in_excision_region = Minkowski.excisionRegion(0.0, x, 0.0, 0.0)

      -- The state is sqrt(gamma) (D, B, phi, psi); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local sqrt_det = math.sqrt(spatial_det)
      return sqrt_det * Dx, sqrt_det * Dy, sqrt_det * Dz, sqrt_det * Bx, sqrt_det * By, sqrt_det * Bz, 0.0, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
