-- Electromagnetic wave in a relativistically hot electron-positron plasma with two special
-- relativistic Euler fluids and Maxwell's equations, the finite-volume counterpart of
-- vlasov/creg/rt_dg_sr_5m_em_wave_1x.c (c = 1). The transverse wave E_y = E_0 cos(k x - omega t),
-- B_z = (k / omega) E_y, with the quiver velocities v_y = -(q / (m h)) (E_0 / omega) sin(k x -
-- omega t) of the species, is an exact solution of the linearized equations with omega^2 = 2
-- omega_p^2 / h + k^2: omega_p = 1 for one species, and the specific enthalpy
-- h = K_3(1)/K_2(1) = 4.3704 of the gas (Synge gas with three velocity dimensions, Theta = 1) in
-- the inertia. With k = 1, omega = 1.207319 (a cold plasma has 1.732); E_0 = 1e-3. The step is the
-- symmetric sequence of the finite-volume solver, half of the implicit fluid-Maxwell source step on
-- either side of the transport.
--
-- Figures of merit at t = 20, 3.84 wave periods (32 cells, 102 steps): the projection of E_y on
-- cos(k x) and sin(k x) has the amplitude E_0 (1 - 1.6e-3) and the phase error 1.5e-2 rad. The
-- relative L2 errors are 1.5e-2 (E_y) and 1.6e-2 (B_z). This Lua run matches the C twin
-- (moments/creg/rt_sr_5m_em_wave.c) to round-off.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Modified Bessel functions of the second kind (scaled by exp(x)) from the Gkeyll math library.
ffi = require "ffi"
ffi.cdef [[
  double gkyl_math_bessel_k_scaled(double order, double x);
]]

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass = 1.0 -- Mass of the electrons and of the positrons.
charge_elc = -1.0 -- Electron charge.
charge_pos = 1.0 -- Positron charge.
n0 = 1.0 -- Rest-frame number density of each species.
T0 = 1.0 -- Temperature (units of the rest-mass energy).
E0 = 1.0e-3 -- Amplitude of the electric field of the wave.
k = 1.0 -- Wavenumber.

-- Derived physical quantities (using normalized code units, c = 1).
h_enth = ffi.C.gkyl_math_bessel_k_scaled(3.0, mass / T0) / ffi.C.gkyl_math_bessel_k_scaled(2.0, mass / T0) -- Specific enthalpy K_3(m/T0)/K_2(m/T0) (Synge gas).
omega = math.sqrt(2.0 * n0 * charge_elc * charge_elc / (epsilon0 * mass * h_enth) + k * k / (epsilon0 * mu0)) -- Wave frequency.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Lx = 2.0 * pi / k -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (Synge gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }
-- Positrons (Synge gas, HLLC fluxes).
pos_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass,
    equation = elc_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
      local vy = -(charge_elc / (mass * h_enth)) * (E0 / omega) * math.sin(k * x)
      local W = 1.0 / math.sqrt(1.0 - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] of the spatial four-velocity (0, W vy, 0).
      return SrEuler.consVars(elc_euler, n0 * mass, T0 / mass, 0.0, W * vy, 0.0)
    end,
  },

  -- Positrons.
  pos = Moments.Species.new {
    charge = charge_pos, mass = mass,
    equation = pos_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
      local vy = -(charge_pos / (mass * h_enth)) * (E0 / omega) * math.sin(k * x)
      local W = 1.0 / math.sqrt(1.0 - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] of the spatial four-velocity (0, W vy, 0).
      return SrEuler.consVars(pos_euler, n0 * mass, T0 / mass, 0.0, W * vy, 0.0)
    end,
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Electric field, magnetic field and correction potentials.
      return 0.0, E0 * math.cos(k * x), 0.0, 0.0, 0.0, (k / omega) * E0 * math.cos(k * x), 0.0, 0.0
    end,
  }
}

-- Run application.
momentApp:run()
