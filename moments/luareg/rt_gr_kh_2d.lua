-- 2D relativistic Kelvin-Helmholtz instability test for the general relativistic Euler equations.
-- Input parameters lightly adapted from the initial conditions in Section 4.3.2, from the article:
-- J. M. Stone, K. Tomida, C. J. White and K. G. Felker (2020), "The Athena++ Adaptive Mesh Refinement Framework: Design and Magnetohydrodynamic Solvers",
-- The Astrophysical Journal Supplement Series, Volume 249 (1): 1-40.
-- https://arxiv.org/abs/2005.06651
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler
local Minkowski = G0.Moments.Spacetime.Minkowski

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

rho_u = 1.5 -- Upper fluid mass density.
u_u = 0.25 -- Upper fluid x-velocity.
v_u = 1.0 / 400.0 -- Upper fluid y-velocity.
p_u = 20.0 -- Upper fluid pressure.

rho_l = 0.5 -- Lower fluid mass density.
u_l = 0.25 -- Lower fluid x-velocity.
v_l = 1.0 / 400.0 -- Lower fluid y-velocity.
p_l = 20.0 -- Lower fluid pressure.

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 128 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 0.5 -- Domain size (y-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

y_loc = 0.0 -- Fluid boundary (y-direction).

momentApp = Moments.App.new {
  
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, -0.5 * Ly },
  upper = { Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.Minkowski.new { },
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = GREuler.new {
      gasGamma = gas_gamma,
      rpType = "lax"
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      
      local rho = 0.0
      local u = 0.0
      local v = 0.0
      local p = 0.0
    
      if y > y_loc then
        rho = rho_u -- Fluid mass density (upper).
        u = u_u * math.tanh(100.0 * y) -- Fluid x-velocity (upper).
        v = v_u * math.sin(2.0 * pi * x) * math.exp(-100.0 * y * y) -- Fluid y-velocity (upper).
        p = p_u -- Fluid pressure (upper).
      else
        rho = rho_l -- Fluid mass density (lower).
        u = u_l * math.tanh(100.0 * y) -- Fluid x-velocity (lower).
        v = v_l * math.sin(2.0 * pi * x) * math.exp(-100.0 * y * y) -- Fluid y-velocity (lower).
        p = p_l -- Fluid pressure (lower).
      end

      local spatial_metric = Minkowski.spatialMetricTensor(0.0, x, y, 0.0)
      local spatial_det = Minkowski.spatialMetricDeterminant(0.0, x, y, 0.0)
      local in_excision_region = Minkowski.excisionRegion(0.0, x, y, 0.0)

      -- The state is sqrt(gamma) (D, S_i, tau); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local vel = { u, v, 0.0 } -- Fluid velocity seen by the Eulerian observer (index up).
      local cov_vel = { 0.0, 0.0, 0.0 } -- Fluid velocity (index down).
      local v_sq = 0.0

      for i = 1, 3 do
        for j = 1, 3 do
          cov_vel[i] = cov_vel[i] + spatial_metric[i][j] * vel[j]
        end
        v_sq = v_sq + cov_vel[i] * vel[i]
      end

      local W = 1.0 / math.sqrt(1.0 - v_sq) -- Lorentz factor.
      local hm1 = (gas_gamma / (gas_gamma - 1.0)) * (p / rho) -- Specific enthalpy less one.

      local sqrt_det = math.sqrt(spatial_det)
      local rho_rel = sqrt_det * rho * W -- Fluid relativistic mass density.
      local mom_x = sqrt_det * rho * (1.0 + hm1) * (W * W) * cov_vel[1] -- Fluid momentum density (x-direction, index down).
      local mom_y = sqrt_det * rho * (1.0 + hm1) * (W * W) * cov_vel[2] -- Fluid momentum density (y-direction, index down).
      local mom_z = sqrt_det * rho * (1.0 + hm1) * (W * W) * cov_vel[3] -- Fluid momentum density (z-direction, index down).
      -- Fluid energy density less the relativistic mass density, rho h W^2 - p - rho W, with the
      -- rest mass removed term by term: rho W (W - 1) = rho W^3 v^2 / (W + 1).
      local Etot = sqrt_det * ((rho * W * (W * W) * v_sq / (W + 1.0)) + (rho * hm1 * (W * W)) - p)

      return rho_rel, mom_x, mom_y, mom_z, Etot
    end,

    evolve = true, -- Evolve species?
    limiter = G0.WaveLimiter.MinMod,
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
