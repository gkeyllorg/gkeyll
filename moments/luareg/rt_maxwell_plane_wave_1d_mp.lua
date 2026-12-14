-- Traveling electromagnetic plane wave with the finite-volume Maxwell solver and the MP scheme
-- (1D). A unit-amplitude plane wave with two wavelengths per box length along x is advanced for
-- five periods on a periodic domain, after which it must coincide with its initial state. After
-- five periods the cell averages return to their initial state to 8e-4 in the relative L2 norm,
-- with the energy conserved to 2e-3.
local Moments = G0.Moments

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.

E0 = 1.0 / math.sqrt(2.0) -- Reference electric field strength.
k_wave_x = 2.0 -- Wave number (x-direction).

-- Derived physical quantities (using normalized code units).
k_norm = math.sqrt(k_wave_x * k_wave_x) -- Wave number normalization factor.
k_xn = k_wave_x / k_norm -- Normalized wave number (x-direction).

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_period = Lx / (k_wave_x / math.sqrt(epsilon0 * mu0)) -- Wave period.
t_end = 5.0 * t_period -- Final simulation time.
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
  schemeType = G0.SchemeType.MP,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },
      
  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local phi = ((2.0 * pi) / Lx) * (k_wave_x * x)

      local Ex = 0.0 -- Total electric field (x-direction).
      local Ey = E0 * math.cos(phi) -- Total electric field (y-direction).
      local Ez = E0 * math.cos(phi) -- Total electric field (z-direction).
    
      local Bx = 0.0 -- Total magnetic field (x-direction).
      local By = -E0 * math.cos(phi) * k_xn -- Total magnetic field (y-direction).
      local Bz = E0 * math.cos(phi) * k_xn -- Total magnetic field (z-direction).

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

    evolve = true -- Evolve field?
  }
}
  
-- Run application.
momentApp:run()
  