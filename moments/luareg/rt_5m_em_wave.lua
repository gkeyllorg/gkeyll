-- Electromagnetic wave in a two-fluid plasma with 5-moment (Euler) fluids and Maxwell's
-- equations, the finite-volume counterpart of vlasov/creg/rt_dg_5m_em_wave_1x.c. The transverse
-- wave E_y = E_0 cos(k x - omega t), B_z = (k / omega) E_y, with the quiver velocities u_y = -(q
-- / m) (E_0 / omega) sin(k x - omega t) of the electrons and the ions, is an exact solution of
-- the linearized equations with omega^2 = omega_p^2 + c^2 k^2 and omega_p^2 the sum of n q^2 /
-- (epsilon_0 m) over the species. With m_i / m_e = 25, n = 1, k = 1 and c = 1, omega = 1.428286;
-- E_0 = 1e-3. The step is the symmetric sequence of the finite-volume solver, half of the
-- implicit fluid-Maxwell source step on either side of the transport.
--
-- Figures of merit at t = 20, 4.5 wave periods (32 cells, 102 steps, omega dt = 0.28): the fitted
-- amplitude of E_y is E_0 (1 - 1.6e-3) and its phase error 3.6e-2 rad. The relative L2 errors are
-- 3.6e-2 (E_y) and 3.7e-2 (B_z). This Lua run matches the C twin (moments/creg/rt_5m_em_wave.c) to
-- round-off.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 25.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.

n0 = 1.0 -- Number density.
T0 = 0.01 -- Temperature of both species.
E0 = 1.0e-3 -- Amplitude of the electric field of the wave.
k = 1.0 -- Wavenumber.

-- Derived physical quantities (using normalized code units).
omega_p_sq = n0 * (charge_elc * charge_elc / mass_elc + charge_ion * charge_ion / mass_ion) / epsilon0 -- Plasma frequency squared (both species).
omega = math.sqrt(omega_p_sq + k * k / (epsilon0 * mu0)) -- Wave frequency.

-- Simulation parameters.
Nx = 32 -- Cell count (configuration space: x-direction).
Lx = 2.0 * pi / k -- Domain size (configuration space: x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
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
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Electrons (HLLC fluxes).
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
      local rho = n0 * mass_elc
      local uy = -(charge_elc / mass_elc) * (E0 / omega) * math.sin(k * x)

      -- Mass density, momentum density and total energy density.
      return rho, 0.0, rho * uy, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * uy * uy
    end,
  },

  -- Ions (HLLC fluxes).
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
      local rho = n0 * mass_ion
      local uy = -(charge_ion / mass_ion) * (E0 / omega) * math.sin(k * x)

      -- Mass density, momentum density and total energy density.
      return rho, 0.0, rho * uy, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * uy * uy
    end,
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Electric field.
      local Ex = 0.0
      local Ey = E0 * math.cos(k * x)
      local Ez = 0.0
      -- Magnetic field.
      local Bx = 0.0
      local By = 0.0
      local Bz = (k / omega) * E0 * math.cos(k * x)

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,
  }
}

-- Run application.
momentApp:run()
