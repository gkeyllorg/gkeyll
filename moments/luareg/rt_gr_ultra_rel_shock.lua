-- Non-zero tangential velocity Riemann problem for the general relativistic Euler equations, assuming an ultra-relativistic equation of state.
-- Input parameters taken from the initial conditions in Figure 3 (Riemann problem 1), from the article:
-- P. Mach and M. Piętka (2010), "Exact solution of the hydrodynamical Riemann problem with nonzero tangential velocities and the ultrarelativistic equation of state",
-- Physical Review E, Volume 81 (4): 046313.
-- https://arxiv.org/abs/0905.0349
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GRUltraRelEuler = G0.Moments.Eq.GRUltraRelEuler
local Minkowski = G0.Moments.Spacetime.Minkowski

-- Physical constants (using normalized code units).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

el = 1.0 -- Left fluid rest-frame energy density.
ul = 0.5 -- Left fluid normal velocity.
vl = 1.0 / 3.0 -- Left fluid tangential velocity.

er = 20.0 -- Right fluid rest-frame energy density.
ur = 0.5 -- Right fluid normal velocity.
vr = 0.5 -- Right fluid tangential velocity.

-- Simulation parameters.
Nx = 4096 -- Cell count (x-direction).
Lx = 2.0 -- Domain size (x-direction).
cfl_frac = 0.95 -- CFL coefficient.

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

  -- Fluid.
  fluid = Moments.Species.new {
    equation = GRUltraRelEuler.new {
      gasGamma = gas_gamma,
      rpType = "lax"
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]
      
      local e = 0.0
      local u = 0.0
      local v = 0.0

      if x < 0.0 then
        e = el -- Fluid rest-frame energy density (left).
        u = ul -- Fluid normal velocity (left).
        v = vl -- Fluid tangential velocity (left).
      else
        e = er -- Fluid rest-frame energy density (right).
        u = ur -- Fluid normal velocity (right).
        v = vr -- Fluid tangential velocity (right).
      end

      local spatial_metric = Minkowski.spatialMetricTensor(0.0, x, 0.0, 0.0)
      local spatial_det = Minkowski.spatialMetricDeterminant(0.0, x, 0.0, 0.0)
      local in_excision_region = Minkowski.excisionRegion(0.0, x, 0.0, 0.0)

      -- The state is sqrt(gamma) (E, S_i); cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0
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

      local e_W_sq = e / (1.0 - v_sq) -- Fluid rest-frame energy density times the square of the Lorentz factor.

      local sqrt_det = math.sqrt(spatial_det)
      local Etot = sqrt_det * e_W_sq * (1.0 + (gas_gamma - 1.0) * v_sq) -- Fluid total energy density, (e + p) W^2 - p.
      local mom_x = sqrt_det * gas_gamma * e_W_sq * cov_vel[1] -- Fluid momentum density (x-direction, index down).
      local mom_y = sqrt_det * gas_gamma * e_W_sq * cov_vel[2] -- Fluid momentum density (y-direction, index down).
      local mom_z = sqrt_det * gas_gamma * e_W_sq * cov_vel[3] -- Fluid momentum density (z-direction, index down).

      return Etot, mom_x, mom_y, mom_z
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
