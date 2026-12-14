-- 2D star in a rotating background on the spacetime of a spinning (Kerr) black hole, for the general relativistic Euler equations,
-- assuming a stiff equation of state.
-- Input parameters describe a star (a disc of ultra-relativistic gas at rest, centred on the black hole) inside a lighter gas in rigid rotation.
-- The spacetime is that of the black hole from the start.
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GRUltraRelEuler = G0.Moments.Eq.GRUltraRelEuler
local BlackHole = G0.Moments.Spacetime.BlackHole

-- Physical constants (using normalized code units).
gas_gamma = 2.0 -- Adiabatic index.

eb = 1.0 -- Background fluid rest-frame energy density.
omega_b = 0.2 -- Background fluid angular velocity.

es = 10.0 -- Star fluid rest-frame energy density.
omega_s = 0.0 -- Star fluid angular velocity.

-- Spacetime parameters (using geometric units).
mass = 0.3 -- Mass of the black hole.
spin = 0.9 -- Spin of the black hole.

pos_x = 2.5 -- Position of the black hole (x-direction).
pos_y = 2.5 -- Position of the black hole (y-direction).
pos_z = 0.0 -- Position of the black hole (z-direction).

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 256 -- Cell count (y-direction).
Lx = 5.0 -- Domain size (x-direction).
Ly = 5.0 -- Domain size (y-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 2.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

r_star = 1.5 -- Star radius.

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
    metric = Moments.Spacetime.BlackHole.new {
      mass = mass,
      spin = spin,
      posX = pos_x,
      posY = pos_y,
      posZ = pos_z
    },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  fluid = Moments.Species.new {
    equation = GRUltraRelEuler.new {
      gasGamma = gas_gamma,
      rpType = "lax"
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local e = 0.0
      local u = 0.0
      local v = 0.0

      local r = math.sqrt((x - (0.5 * Lx)) * (x - (0.5 * Lx)) + (y - (0.5 * Ly)) * (y - (0.5 * Ly)))

      if r <= r_star then
        e = es -- Fluid rest-frame energy density (star).
        u = -omega_s * (y - (0.5 * Ly)) -- Fluid velocity (star).
        v = omega_s * (x - (0.5 * Lx))
      else
        e = eb -- Fluid rest-frame energy density (background).
        u = -omega_b * (y - (0.5 * Ly)) -- Fluid velocity (background).
        v = omega_b * (x - (0.5 * Lx))
      end

      local spatial_metric = BlackHole.spatialMetricTensor(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local spatial_det = BlackHole.spatialMetricDeterminant(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local in_excision_region = BlackHole.excisionRegion(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)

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
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
