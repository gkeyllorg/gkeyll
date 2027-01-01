-- Ohm's law of a driven electron-ion pair in 1x, next to two species that take no part in it. The
-- state is uniform with periodic boundaries. An applied acceleration pushes the electrons along x
-- and an opposite one the ions, with equal and opposite forces per unit volume. The electric
-- field E_x = E0 pulls them back, and the friction of the pair (hasCollision, nuBase, with
-- K = nu_ei rho_e and nu_ei = 0.025) balances the rest,
--   rho_e a_e - e n E0 + K (u_i - u_e) = 0,   rho_i a_i + e n E0 + K (u_e - u_i) = 0.
-- An applied current J_app = e n (u_e - u_i) cancels the current of the pair, so E_x stays at E0.
-- The run starts in this balance, with u_e = 2.8846e-4, u_i = -1.1538e-5 and no total momentum.
-- The other two species start at rest and do not collide. The dust is charged, and an applied
-- acceleration -q E0/m holds it in the field. The neutral gas feels no force.
--
-- Figures of merit (4 cells, 200 steps of dt = 10, so nu_ei dt = 0.25 and omega_pe dt = 10). E_x
-- stays at E0 within 1e-12 of it, and the flows of the pair stay within 2e-14 of their values.
-- The dust and the neutrals stay at rest (|u| < 1e-18) with unchanged energies. The internal
-- energy of the pair rises by the heat of the drive, K (u_e - u_i)^2 t = 4.5e-6 per unit length
-- at t = 2000, within 3e-11 of it.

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
mass_dust = 10.0 -- Dust mass.
charge_dust = 1.0 -- Dust charge.
mass_neut = 4.0 -- Neutral mass.
n0 = 1.0 -- Number density of the electrons and of the ions.
n_spec = 0.5 -- Number density of the dust and of the neutrals.
T0 = 1.0e-3 -- Temperature of each species.
nu_ei = 0.025 -- Electron-ion collision frequency.
E0 = -1.0e-6 -- Electric field (x-direction).
accel_elc = 6.5e-6 -- Electron applied acceleration (x-direction).

-- Derived physical quantities (using normalized code units).
accel_ion = -(mass_elc / mass_ion) * accel_elc -- Ion applied acceleration (x-direction).
accel_dust = -charge_dust * E0 / mass_dust -- Dust applied acceleration (x-direction).
K_ei = nu_ei * n0 * mass_elc -- Exchange coefficient of the electrons and the ions.
u_rel = n0 * (mass_elc * accel_elc + charge_elc * E0) / K_ei -- Electron velocity minus ion velocity.
u_elc = u_rel * mass_ion / (mass_elc + mass_ion) -- Electron velocity (x-direction).
u_ion = -u_rel * mass_elc / (mass_elc + mass_ion) -- Ion velocity (x-direction).
J_app = -n0 * (charge_elc * u_elc + charge_ion * u_ion) -- Applied current (x-direction).
nu_base_ei = nu_ei / (n0 * mass_ion) -- Scaling factor of the electron-ion collision frequency.

-- Simulation parameters.
Nx = 4 -- Cell count (x-direction).
Lx = 40.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 2000.0 -- Final simulation time.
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

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  periodicDirs = { 1 }, -- Periodic directions (x-direction only).

  -- Collisions of the electrons with the ions, K = nuBase rho_elc rho_ion. The rows and the
  -- columns follow the species in the order of their names.
  hasCollision = true,
  nuBase = {
    { 0.0, 0.0, 0.0, 0.0 },
    { 0.0, 0.0, nu_base_ei, 0.0 },
    { 0.0, nu_base_ei, 0.0, 0.0 },
    { 0.0, 0.0, 0.0, 0.0 }
  },

  -- Dust.
  dust = Moments.Species.new {
    charge = charge_dust, mass = mass_dust,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n_spec * mass_dust -- Dust mass density.
      local u = 0.0
      local mom_x = rho * u -- Dust momentum density (x-direction).
      local E_tot = n_spec * T0 / (gas_gamma - 1.0) + 0.5 * rho * u * u -- Dust total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
    end,

    -- Applied acceleration function.
    appliedAcceleration = function (t, xn)
      return accel_dust, 0.0, 0.0
    end,

    evolve = true -- Evolve species?
  },

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_elc -- Electron mass density.
      local u = u_elc
      local mom_x = rho * u -- Electron momentum density (x-direction).
      local E_tot = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u * u -- Electron total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
    end,

    -- Applied acceleration function.
    appliedAcceleration = function (t, xn)
      return accel_elc, 0.0, 0.0
    end,

    evolve = true -- Evolve species?
  },

  -- Ions.
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_ion -- Ion mass density.
      local u = u_ion
      local mom_x = rho * u -- Ion momentum density (x-direction).
      local E_tot = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u * u -- Ion total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
    end,

    -- Applied acceleration function.
    appliedAcceleration = function (t, xn)
      return accel_ion, 0.0, 0.0
    end,

    evolve = true -- Evolve species?
  },

  -- Neutrals.
  neut = Moments.Species.new {
    charge = 0.0, mass = mass_neut,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n_spec * mass_neut -- Neutral mass density.
      local u = 0.0
      local mom_x = rho * u -- Neutral momentum density (x-direction).
      local E_tot = n_spec * T0 / (gas_gamma - 1.0) + 0.5 * rho * u * u -- Neutral total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
    end,

    evolve = true -- Evolve species?
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    -- Initial conditions function.
    init = function (t, xn)
      return E0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    -- Applied current function.
    appliedCurrent = function (t, xn)
      return J_app, 0.0, 0.0
    end,

    evolve = true -- Evolve field?
  }
}

-- Run application.
momentApp:run()
