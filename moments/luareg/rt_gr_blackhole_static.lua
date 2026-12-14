-- 2D ring-accretion problem onto a static (Schwarzschild) black hole, for the general relativistic Euler equations.
-- Input parameters describe an asymmetrical ring of cold relativistic gas accreting onto a non-rotating black hole.
-- Uses the Lax flux with the largest speed in the curved coordinates.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler
local BlackHole = G0.Moments.Spacetime.BlackHole

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rhob = 0.01 -- Background fluid mass density.
ub = 0.0 -- Background fluid velocity.
pb = 0.01 -- Background fluid pressure.

rhol = 1.0 -- Left ring fluid mass density.
ul = 0.0 -- Left ring fluid velocity.
pl = 0.1 -- Left ring fluid pressure.

rhor = 2.0 -- Right ring fluid mass density.
ur = 0.0 -- Right ring fluid velocity.
pr = 0.1 -- Right ring fluid pressure.

-- Spacetime parameters (using geometric units).
mass = 0.3 -- Mass of the black hole.
spin = 0.0 -- Spin of the black hole.

pos_x = 2.5 -- Position of the black hole (x-direction).
pos_y = 2.5 -- Position of the black hole (y-direction).
pos_z = 0.0 -- Position of the black hole (z-direction).

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 256 -- Cell count (y-direction).
Lx = 5.0 -- Domain size (x-direction).
Ly = 5.0 -- Domain size (y-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

r_inner = 1.2 -- Ring inner radius.
r_outer = 2.4 -- Ring outer radius.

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
    equation = GREuler.new {
      gasGamma = gas_gamma,
      rpType = "lax"
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      
      local rho = 0.0
      local u = 0.0
      local p = 0.0
    
      local r = math.sqrt((x - (0.5 * Lx)) * (x - (0.5 * Lx)) + (y - (0.5 * Ly)) * (y - (0.5 * Ly)))

      if r > r_inner and r < r_outer then
        if x < (0.5 * Lx) then
          rho = rhol -- Fluid mass density (left ring).
          u = ul -- Fluid velocity (left ring).
          p = pl --Fluid pressure (left ring).
        else
          rho = rhor -- Fluid mass density (right ring).
          u = ur -- Fluid velocity (right ring).
          p = pr -- Fluid pressure (right ring).
        end
      else
        rho = rhob -- Fluid mass density (background).
        u = ub -- Fluid velocity (background).
        p = pb -- Fluid pressure (background).
      end

      local spatial_metric = BlackHole.spatialMetricTensor(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local spatial_det = BlackHole.spatialMetricDeterminant(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)
      local in_excision_region = BlackHole.excisionRegion(mass, spin, pos_x, pos_y, pos_z, 0.0, x, y, 0.0)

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
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
