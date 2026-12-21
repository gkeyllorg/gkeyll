-- MHD rotor (the first rotor problem of Toth, JCP 161 (2000), after Balsara & Spicer, JCP 149
-- (1999)): a dense disk spins in a uniform field and launches torsional Alfven waves.
local Moments = G0.Moments
local MHD = G0.Moments.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 1.4 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rho_in = 10.0 -- Fluid mass density (disk).
rho_out = 1.0 -- Fluid mass density (ambient).
p = 1.0 -- Fluid pressure.
u0 = 2.0 -- Rim speed of the disk.
r0 = 0.1 -- Radius of the disk.
r1 = 0.115 -- Outer radius of the taper.
B0 = 5.0 / math.sqrt(4.0 * pi) -- Magnetic field strength (x-direction).

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 128 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
cfl_frac = 0.7 -- CFL coefficient (GLM with dimensional splitting: stable for <= 0.7).
glm_alpha = 0.4 -- Damping of the GLM correction potential.

t_end = 0.15 -- Final simulation time.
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

  -- Fluid.
  fluid = Moments.Species.new {
    equation = MHD.new {
      gasGamma = gas_gamma,
      mu0 = mu0,
      divergenceConstraint = G0.DivB.GLM,
      glmAlpha = glm_alpha
    },

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      local r = math.sqrt(x * x + y * y)

      local rho = rho_out -- Fluid mass density.
      local u = 0.0 -- Fluid velocity (x-direction).
      local v = 0.0 -- Fluid velocity (y-direction).
      if r < r0 then
        rho = rho_in
        u = -u0 * y / r0
        v = u0 * x / r0
      elseif r < r1 then
        local f = (r1 - r) / (r1 - r0) -- Linear taper between the disk and the ambient fluid.
        rho = rho_out + (rho_in - rho_out) * f
        u = -f * u0 * y / r
        v = f * u0 * x / r
      end
      local w = 0.0 -- Fluid velocity (z-direction).

      local Bx = B0 -- Magnetic field (x-direction).
      local By = 0.0 -- Magnetic field (y-direction).
      local Bz = 0.0 -- Magnetic field (z-direction).

      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = rho * v -- Fluid momentum density (y-direction).
      local mom_z = rho * w -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) + (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0) -- Fluid total energy density.

      return rho, mom_x, mom_y, mom_z, Etot, Bx, By, Bz, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
