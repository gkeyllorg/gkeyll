-- Damped plasma oscillation of electron and ion Euler fluids on a 2x mapped grid with periodic
-- boundaries. The state is uniform. The species start with opposite momenta along x and no
-- field, and the electron velocity is 0.01. Their relative velocity drives E_x, which oscillates
-- at omega_0 with omega_0^2 = omega_pe^2 + omega_pi^2 = 1.04 (m_i/m_e = 25, n = 1). Collisions at
-- the Spitzer frequency (hasSpitzerCollision, collisionFactor = 250) give nu_ei = 0.083014 at
-- T = 0.01 and damp the relative velocity at the rate nu = nu_ei (1 + m_e/m_i) = 0.086335. The
-- field energy decays at the rate nu and the field oscillates at the frequency
-- omega_d = sqrt(omega_0^2 - nu^2/4) = 1.018890. The map x = u + a sin(k u) sin(k v),
-- y = v - a sin(k u) sin(2 k v), with a = 0.05 Lx and k = 2 pi/Lx, bends the grid lines, so the
-- faces are not aligned with the flow and the field.
--
-- Figures of merit (16 x 16 cells, 501 steps of dt = 0.0999). The E_x energy decays at the rate
-- 0.08614 and oscillates at the frequency 1.018676. Time-centred half steps of this dt give
-- 0.086279 and 1.018671. A sweep in one direction does not keep a uniform state on this grid,
-- and the split update leaves an error that falls with the cell size. The E_y energy reaches
-- 1e-4 of the E_x energy, and the electron density varies by 0.4 percent across the grid at the
-- final time. The masses change by less than 2e-15 of their values and the sum of the fluid and
-- field energies by 8e-7.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 25.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
n0 = 1.0 -- Number density of both species.
T0 = 0.01 -- Temperature of both species.
u_elc = 1.0e-2 -- Electron velocity (x-direction).
coll_fac = 250.0 -- Multiplicative factor of the Spitzer collision time.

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

  -- Electron-ion collisions at the Spitzer frequency.
  hasCollision = true,
  hasSpitzerCollision = true,
  collisionFactor = coll_fac,

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rhoe = n0 * mass_elc -- Electron mass density.
      local mome_x = rhoe * u_elc -- Electron momentum density (x-direction).
      local Ee_tot = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rhoe * u_elc * u_elc -- Electron total energy density.

      return rhoe, mome_x, 0.0, 0.0, Ee_tot
    end,

    evolve = true -- Evolve species?
  },

  -- Ions.
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rhoi = n0 * mass_ion -- Ion mass density.
      local momi_x = rhoi * u_ion -- Ion momentum density (x-direction).
      local Ei_tot = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rhoi * u_ion * u_ion -- Ion total energy density.

      return rhoi, momi_x, 0.0, 0.0, Ei_tot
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
