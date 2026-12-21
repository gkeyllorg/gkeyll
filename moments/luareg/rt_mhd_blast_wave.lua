-- MHD blast wave (Gardiner & Stone, JCP 205 (2005); after Balsara & Spicer, JCP 149 (1999)): an
-- overpressured disk expands into a plasma of beta 0.2 threaded by an oblique field.
local Moments = G0.Moments
local MHD = G0.Moments.Eq.MHD

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rho = 1.0 -- Fluid mass density.
p_in = 10.0 -- Fluid pressure (disk).
p_out = 0.1 -- Fluid pressure (ambient).
r0 = 0.1 -- Radius of the disk.
B0 = 1.0 -- Magnetic field strength.
theta = pi / 4.0 -- Angle of the magnetic field to the x-axis.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 192 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.5 -- Domain size (y-direction).
cfl_frac = 0.7 -- CFL coefficient (GLM with dimensional splitting: stable for <= 0.7).
glm_alpha = 0.4 -- Damping of the GLM correction potential.

t_end = 0.2 -- Final simulation time.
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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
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

      local u = 0.0 -- Fluid velocity (x-direction).
      local v = 0.0 -- Fluid velocity (y-direction).
      local w = 0.0 -- Fluid velocity (z-direction).
      local p = p_out -- Fluid pressure.
      if r < r0 then
        p = p_in
      end

      local Bx = B0 * math.cos(theta) -- Magnetic field (x-direction).
      local By = B0 * math.sin(theta) -- Magnetic field (y-direction).
      local Bz = 0.0 -- Magnetic field (z-direction).

      local mom_x = rho * u -- Fluid momentum density (x-direction).
      local mom_y = rho * v -- Fluid momentum density (y-direction).
      local mom_z = rho * w -- Fluid momentum density (z-direction).
      local Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) + (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0) -- Fluid total energy density.

      return rho, mom_x, mom_y, mom_z, Etot, Bx, By, Bz, 0.0
    end,

    evolve = true -- Evolve species?
  }
}

-- Run application.
momentApp:run()
