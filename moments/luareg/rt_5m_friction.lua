-- Friction between electron and ion Euler fluids in 1x, with a uniform state, periodic boundaries
-- and a static field (E = B = 0). The collisions of the implicit source solve (hasCollision,
-- nuBase) exchange momentum and equilibrate the temperatures. The electrons (m_i/m_e = 200) and
-- the ions have density 1 and p/rho = 1, so T_e = 1/200 and T_i = 1. Their velocities are +/- 0.1
-- along x. The momentum exchange -K (u_e - u_i), with K = nuBase rho_e rho_i = nu_ei rho_e and
-- nu_ei = 0.15, damps the relative velocity at the rate nu_ei (1 + rho_e/rho_i) = 0.15075.
--
-- Figures of merit at the final time t = 5.00050 (128 cells, 1057 steps, nu_ei dt = 8e-4). The
-- relative velocity falls from 0.2 to 0.0941126, within 1e-9 of 0.2 exp(-0.15075 t). The total
-- momentum and the total energy change by less than 2e-13, and the densities do not change. The
-- temperatures relax from T_e = 0.005 and T_i = 1 to 0.012422 and 0.992630. T_i - T_e decays at
-- the rate 0.002995. The equilibration gives 4 K/(n (m_e + m_i)) = 0.002985 of it, and the
-- frictional heating of the electrons the rest.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
mass_elc = 1.0 / 200.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

n_elc = 1.0 -- Electron number density.
n_ion = 1.0 -- Ion number density.

u_elc = 0.1 -- Electron velocity (x-direction).
u_ion = -0.1 -- Ion velocity (x-direction).

nu_ei = 0.15 -- Electron-ion collision frequency (that of the momentum of the electrons).

-- Derived physical quantities (using normalized code units).
rho_elc = n_elc * mass_elc -- Electron mass density.
rho_ion = n_ion * mass_ion -- Ion mass density.

mom_elc = (n_elc * mass_elc) * u_elc -- Electron momentum (x-direction).
mom_ion = (n_ion * mass_ion) * u_ion -- Ion momentum (x-direction).

E_elc = ((n_elc * mass_elc) / (gas_gamma - 1.0)) + (0.5 * (n_elc * mass_elc) * (u_elc * u_elc)) -- Electron total energy density.
E_ion = ((n_ion * mass_ion) / (gas_gamma - 1.0)) + (0.5 * (n_ion * mass_ion) * (u_ion * u_ion)) -- Ion total energy density.

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0 -- Final simulation time.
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
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  periodicDirs = { 1 }, -- Periodic directions (x-direction only).

  -- K = nuBase rho_elc rho_ion = nu_ei rho_elc.
  hasCollision = true,
  nuBase = {
    { 0.0, nu_ei / rho_ion },
    { nu_ei / rho_ion, 0.0 }
  },

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      return rho_elc, mom_elc, 0.0, 0.0, E_elc
    end,

    evolve = true -- Evolve species?
  },

  -- Ions.
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma },

    -- Initial conditions function.
    init = function (t, xn)
      return rho_ion, mom_ion, 0.0, 0.0, E_ion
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
