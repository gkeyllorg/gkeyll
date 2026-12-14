-- Traveling electromagnetic plane wave with the finite-volume Maxwell solver on a mapped grid (2D).
-- The unit box is mapped onto itself by the non-orthogonal sinusoidal map
-- x = u + a sin(2 pi u) sin(2 pi v), y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both
-- directions. The plane wave of rt_maxwell_plane_wave_2d (two wavelengths per box length along the
-- diagonal) is advanced for five periods, after which it must coincide with its initial state.
-- After five periods the cell averages return to their initial state to 3e-1 in the relative L2
-- norm (each cell weighted by the Jacobian of the map at its center), with the energy conserved to
-- 4e-2.
local Moments = G0.Moments

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.

E0 = 1.0 / math.sqrt(3.0) -- Reference electric field strength.
k_wave_x = 2.0 -- Wave number (x-direction).
k_wave_y = 2.0 -- Wave number (y-direction).

-- Derived physical quantities (using normalized code units).
k_norm = math.sqrt((k_wave_x * k_wave_x) + (k_wave_y * k_wave_y)) -- Wave number normalization factor.
k_xn = k_wave_x / k_norm -- Normalized wave number (x-direction).
k_yn = k_wave_y / k_norm -- Normalized wave number (y-direction).
light_speed = 1.0 / math.sqrt(epsilon0 * mu0) -- Speed of light.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.
cfl_frac = 1.0 -- CFL coefficient.

t_period = 1.0 / (light_speed * math.sqrt((k_wave_x / Lx)^2 + (k_wave_y / Ly)^2)) -- Wave period.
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
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    -- Computational coordinates (u, v) to physical coordinates (x, y): a non-orthogonal
    -- sinusoidal map of the box onto itself.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local su = math.sin(2.0 * pi * u / Lx)

      return u + map_amp * su * math.sin(2.0 * pi * v / Ly),
        v - map_amp * su * math.sin(4.0 * pi * v / Ly)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      -- Physical coordinates of the computational coordinates xn.
      local u, v = xn[1], xn[2]
      local su = math.sin(2.0 * pi * u / Lx)
      local x = u + map_amp * su * math.sin(2.0 * pi * v / Ly)
      local y = v - map_amp * su * math.sin(4.0 * pi * v / Ly)

      local phi = (((2.0 * pi) / Lx) * (k_wave_x * x)) + (((2.0 * pi) / Ly) * (k_wave_y * y))

      local Ex = -E0 * math.cos(phi) -- Total electric field (x-direction).
      local Ey = E0 * math.cos(phi) -- Total electric field (y-direction).
      local Ez = E0 * math.cos(phi) -- Total electric field (z-direction).
    
      -- B = (k_hat x E) / c: a single wave traveling along k_hat.
      local Bx = E0 * math.cos(phi) * k_yn / light_speed -- Total magnetic field (x-direction).
      local By = -E0 * math.cos(phi) * k_xn / light_speed -- Total magnetic field (y-direction).
      local Bz = E0 * math.cos(phi) * (k_xn + k_yn) / light_speed -- Total magnetic field (z-direction).

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

    evolve = true, -- Evolve field?
    limiter = G0.WaveLimiter.NoLimiter
  }
}
  
-- Run application.
momentApp:run()
  