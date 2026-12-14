-- Perturbed density test for the general relativistic Euler equations.
-- Input parameters taken from the initial conditions in Section 4.1 (density perturbation), from the article:
-- L. Del Zanna and N. Bucciantini (2002), "An efficient shock-capturing central-type scheme for multidimensional relativistic flows. I. Hydrodynamics",
-- Astronomy and Astrophysics, Volume 390 (3): 1177-1186.
-- https://arxiv.org/abs/astro-ph/0205290
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler
local Minkowski = G0.Moments.Spacetime.Minkowski

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rhol = 5.0 -- Left fluid mass density.
ul = 0.0 -- Left fluid velocity.
pl = 50.0 -- Left fluid pressure.

rhor = 2.0 -- Right fluid mass density.
ur = 0.0 -- Right fluid normal velocity.
pr = 5.0 -- Right fluid pressure.

-- Simulation parameters.
Nx = 4096 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 0.85 -- CFL coefficient.

t_end = 0.35 -- Final simulation time.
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
      local x = xn[1]
      
      local rho = 0.0
      local u = 0.0
      local p = 0.0

      if x < 0.5 then
        rho = rhol -- Fluid mass density (left).
        u = ul -- Fluid velocity (left).
        p = pl -- Fluid pressure (left).
      else
        rho = rhor + 0.3 * math.sin(50.0 * x) -- Fluid mass density (right).
        u = ur -- Fluid velocity (right).
        p = pr -- Fluid pressure (right).
      end

      local spatial_metric = Minkowski.spatialMetricTensor(0.0, x, 0.0, 0.0)
      local spatial_det = Minkowski.spatialMetricDeterminant(0.0, x, 0.0, 0.0)
      local in_excision_region = Minkowski.excisionRegion(0.0, x, 0.0, 0.0)

      -- The state is sqrt(gamma) (D, S_i, tau); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local vel = { u, 0.0, 0.0 } -- Fluid velocity seen by the Eulerian observer (index up).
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
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
