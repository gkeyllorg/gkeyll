-- Relaxation of three charged Euler fluids to a common flow and temperature in 1x, with a uniform
-- state, periodic boundaries and a static field (E = B = 0). Electrons (mass 1, charge -1, T = 1,
-- velocity 0.3), ions (mass 4, charge 1, T = 0.5, at rest) and heavy ions (mass 16, charge 2, T =
-- 0.2, velocity -0.1) have density 1 each. Every pair collides at the Spitzer frequency
-- (hasSpitzerCollision, collisionFactor = 0.05), which changes with the temperatures during the
-- run. At t = 0 the relative flows of the pairs relax at the rates K (1/rho_s + 1/rho_r) = 0.554
-- (electrons and ions), 1.876 (electrons and heavy ions) and 3.243 (ions and heavy ions).
--
-- Figures of merit (4 cells, 87 steps, dt between 0.167 and 0.238). The densities do not change.
-- The total momentum and the total energy change by less than 1e-14 of their values. The species
-- end at the flow and the temperature that carry the momentum and the energy of the initial state,
-- u = sum(rho u)/sum(rho) = -0.061905 to round-off and T = [E - sum(rho) u^2/2]/[(3/2) sum(n)] =
-- 0.585503 to 2e-10. The flows and the temperatures follow the solution of the relaxation equations
-- of the uniform state within 4.8e-4 and 1.8e-4. These differences fall by a factor of 4 with half
-- the time step.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
T_elc = 1.0 -- Electron temperature.
u_elc = 0.3 -- Electron velocity (x-direction).
mass_ion = 4.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
T_ion = 0.5 -- Ion temperature.
u_ion = 0.0 -- Ion velocity (x-direction).
mass_hvy = 16.0 -- Heavy ion mass.
charge_hvy = 2.0 -- Heavy ion charge.
T_hvy = 0.2 -- Heavy ion temperature.
u_hvy = -0.1 -- Heavy ion velocity (x-direction).
n0 = 1.0 -- Number density of each species.
coll_fac = 0.05 -- Multiplicative factor of the Spitzer collision time.

-- Simulation parameters.
Nx = 4 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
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

  -- Collisions of every pair at the Spitzer frequency.
  hasCollision = true,
  hasSpitzerCollision = true,
  collisionFactor = coll_fac,

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_elc -- Electron mass density.
      local mom_x = rho * u_elc -- Electron momentum density (x-direction).
      local E_tot = n0 * T_elc / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc -- Electron total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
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
      local mom_x = rho * u_ion -- Ion momentum density (x-direction).
      local E_tot = n0 * T_ion / (gas_gamma - 1.0) + 0.5 * rho * u_ion * u_ion -- Ion total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
    end,

    evolve = true -- Evolve species?
  },

  -- Heavy ions.
  hvy = Moments.Species.new {
    charge = charge_hvy, mass = mass_hvy,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_hvy -- Heavy ion mass density.
      local mom_x = rho * u_hvy -- Heavy ion momentum density (x-direction).
      local E_tot = n0 * T_hvy / (gas_gamma - 1.0) + 0.5 * rho * u_hvy * u_hvy -- Heavy ion total energy density.

      return rho, mom_x, 0.0, 0.0, E_tot
    end,

    evolve = true -- Evolve species?
  },

  -- Field. The species do not change it.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    evolve = false -- Evolve field?
  }
}

-- Run application.
momentApp:run()
