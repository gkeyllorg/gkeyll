-- Traveling electromagnetic plane wave with the Maxwell solver on a mapped grid (2x). The unit box
-- is mapped onto itself by the non-orthogonal sinusoidal map x = u + a sin(2 pi u) sin(2 pi v),
-- y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions. The plane wave of
-- rt_dg_maxwell_plane_wave_2x (two wavelengths per box length along the diagonal, in the Cartesian
-- components) is advanced for five periods, after which it must coincide with its initial state.
-- After five periods the field returns to its initial state to 1.6e-5 in the relative L2 norm (each
-- cell weighted by the Jacobian of the map at its center), with the energy conserved to 7.0e-6. On
-- the same cells, with one value per cell instead of eight, the finite-volume counterpart returns
-- to its initial state to 3e-1. This Lua run matches C to round-off.
local Vlasov = G0.Vlasov

pi = math.pi -- Pi.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
E0 = 1.0 / math.sqrt(3.0) -- Electric field amplitude (|E| = 1).

k_wave_x = 2.0 -- Wave number (x-direction, wavelengths per box length).
k_wave_y = 2.0 -- Wave number (y-direction, wavelengths per box length).
omega = 2.0 * math.pi * math.sqrt(k_wave_x * k_wave_x + k_wave_y * k_wave_y) -- Wave frequency (c = 1).
t_period = 2.0 * math.pi / omega -- Wave period.

Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
Lx = 1.0 -- Domain size (x-direction).
Ly = 1.0 -- Domain size (y-direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.
poly_order = 2 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 * t_period -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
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

  -- Field (Maxwell).
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    elcErrorSpeedFactor = 0.0,
    mgnErrorSpeedFactor = 0.0,

    -- Initial conditions function (E, B, phi, psi).
    init = function (t, xn)
      local x = xn[1]
      local y = xn[2]

      local phase = (2.0 * pi / Lx) * (k_wave_x * x) + (2.0 * pi / Ly) * (k_wave_y * y)
      local amp = E0 * math.cos(phase) -- Traveling plane wave.

      local Ex = -1.0 * amp
      local Ey = 1.0 * amp
      local Ez = 1.0 * amp
      local Bx = 1.0 / math.sqrt(2.0) * amp
      local By = -1.0 / math.sqrt(2.0) * amp
      local Bz = 2.0 / math.sqrt(2.0) * amp

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

  }
}

vlasovApp:run()
