-- 2D quadrants test for the general relativistic Euler equations.
-- Input parameters taken from the initial conditions in Section 4.2 (Riemann 2-D), from the article:
-- L. Del Zanna and N. Bucciantini (2002), "An efficient shock-capturing central-type scheme for multdimensional flows. I. Hydrodynamics",
-- Astronomy and Astrophysics, Volume 390 (3): 1177-1186.
-- https://arxiv.org/abs/astro-ph/0205290
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler
local Minkowski = G0.Moments.Spacetime.Minkowski

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rho_ul = 0.1 -- Upper-left fluid mass density.
u_ul = 0.99 -- Upper-left fluid x-velocity.
v_ul = 0.0 -- Upper-left fluid y-velocity.
p_ul = 1.0 -- Upper-left fluid pressure.

rho_ur = 0.1 -- Upper-right fluid mass density.
u_ur = 0.0 -- Upper-right fluid x-velocity.
v_ur = 0.0 -- Upper-right fluid y-velocity.
p_ur = 0.01 -- Upper-right fluid pressure.

rho_ll = 0.5 -- Lower-left fluid mass density.
u_ll = 0.0 -- Lower-left fluid x-velocity.
v_ll = 0.0 -- Lower-left fluid y-velocity.
p_ll = 1.0 -- Lower-left fluid pressure.

rho_lr = 0.1 -- Lower-right fluid mass density.
u_lr = 0.0 -- Lower-right fluid x-velocity.
v_lr = 0.99 -- Lower-right fluid y-velocity.
p_lr = 1.0 -- Lower-right fluid pressure.

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 256 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
cfl_frac = 0.8 -- CFL coefficient.

t_end = 0.4 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

loc = 0.5 -- Fluid boundaries (both x and y coordinates).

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
    
      if y > loc then
        if x < loc then
          rho = rho_ul -- Fluid mass density (upper-left).
          u = u_ul -- Fluid x-velocity (upper-left).
          v = v_ul -- Fluid y-velocity (upper-left).
          p = p_ul -- Fluid pressure (upper-left).
        else
          rho = rho_ur -- Fluid mass density (upper-right).
          u = u_ur -- Fluid x-velocity (upper-right).
          v = v_ur -- Fluid y-velocity (upper-right).
          p = p_ur -- Fluid pressure (upper-right).
        end
      else
        if x < loc then
          rho = rho_ll -- Fluid mass density (lower-left).
          u = u_ll -- Fluid x-velocity (lower-left).
          v = v_ll -- Fluid y-velocity (lower-left).
          p = p_ll -- Fluid pressure (lower-left).
        else
          rho = rho_lr -- Fluid mass density (lower-right).
          u = u_lr -- Fluid x-velocity (lower-right).
          v = v_lr -- Fluid y-velocity (lower-right).
          p = p_lr -- Fluid pressure (lower-right).
        end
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
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
