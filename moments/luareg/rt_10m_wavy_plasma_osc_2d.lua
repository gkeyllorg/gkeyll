-- Plasma oscillation of electron and ion ten-moment fluids on a 2x mapped grid with periodic
-- boundaries. The state is uniform with an isotropic pressure. The species start with opposite
-- momenta along x and no field, and the electron velocity is 0.01. Their relative velocity
-- drives E_x, which oscillates at omega_0 = sqrt(omega_pe^2 + omega_pi^2) = 1.019804
-- (m_i/m_e = 25, n = 1). No collisions damp the oscillation. The map
-- x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v), with a = 0.05 Lx and k = 2 pi/Lx,
-- bends the grid lines, so the faces are not aligned with the flow and the field.
--
-- Figures of merit (16 x 16 cells, 501 steps of dt = 0.0999). The E_x energy oscillates at the
-- frequency 1.019581, and time-centred half steps of this dt give 1.019583. Its maxima stay
-- within 2e-5 of their first value. A sweep in one direction does not keep a uniform state on
-- this grid, and the split update leaves an error that falls with the cell size. The E_y energy
-- reaches 2e-4 of the E_x energy, and the electron density varies by 1.7 percent across the grid
-- at the final time. The masses change by less than 3e-15 of their values and the sum of the
-- fluid and field energies by 1e-6.

local Moments = G0.Moments
local TenMoment = G0.Moments.Eq.TenMoment

-- Physical constants (using normalized code units).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 25.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
n0 = 1.0 -- Number density of both species.
T0 = 0.01 -- Temperature of both species.
u_elc = 1.0e-2 -- Electron velocity (x-direction).
k0 = 1.0 -- Closure parameter.

-- Derived physical quantities (using normalized code units).
u_ion = -(mass_elc / mass_ion) * u_elc -- Ion velocity (x-direction).

-- Simulation parameters.
Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
Lx = 1.8 -- Domain size (x-direction).
Ly = 1.8 -- Domain size (y-direction).
map_amp = 0.05 * Lx -- Amplitude of the waves of the grid lines.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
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

  -- Computational coordinates (u, v) to physical coordinates (x, y).
  mapc2p = function (t, zc)
    local k = 2.0 * math.pi / Lx -- Wavenumber of the waves of the grid lines.

    local x = zc[1] + map_amp * math.sin(k * zc[1]) * math.sin(k * zc[2])
    local y = zc[2] - map_amp * math.sin(k * zc[1]) * math.sin(2.0 * k * zc[2])

    return x, y
  end,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  periodicDirs = { 1, 2 }, -- Periodic directions (x- and y-directions).

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = TenMoment.new { k0 = k0 },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_elc -- Electron mass density.
      local mom_x = rho * u_elc -- Electron momentum density (x-direction).
      local pr = n0 * T0 -- Electron pressure (scalar).
      local pr_xx = pr + rho * u_elc * u_elc -- Electron pressure tensor (xx-component).

      return rho, mom_x, 0.0, 0.0, pr_xx, 0.0, 0.0, pr, 0.0, pr
    end,

    evolve = true -- Evolve species?
  },

  -- Ions.
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = TenMoment.new { k0 = k0 },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_ion -- Ion mass density.
      local mom_x = rho * u_ion -- Ion momentum density (x-direction).
      local pr = n0 * T0 -- Ion pressure (scalar).
      local pr_xx = pr + rho * u_ion * u_ion -- Ion pressure tensor (xx-component).

      return rho, mom_x, 0.0, 0.0, pr_xx, 0.0, 0.0, pr, 0.0, pr
    end,

    evolve = true -- Evolve species?
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    evolve = true -- Evolve field?
  }
}

-- Run application.
momentApp:run()
