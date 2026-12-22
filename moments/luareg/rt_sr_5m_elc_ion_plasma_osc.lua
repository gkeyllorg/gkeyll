-- Plasma oscillation of relativistically hot electrons and Newtonian ions, a special relativistic
-- Euler fluid and a 5-moment (Euler) fluid in one fluid-Maxwell source step, the finite-volume
-- counterpart of vlasov/creg/rt_dg_sr_5m_elc_ion_plasma_osc_1x.c (uniform; c = 1). The electrons
-- (Synge gas with three velocity dimensions, Theta = 1) and the ions (m_i = 4 m_e, T = 0.01,
-- adiabatic index 5/3) have density 1 and the uniform velocities 1e-4 and -1.09e-4 along
-- x (no net momentum); there is no field at t = 0. Their current drives an oscillation of E_x at
-- omega_0^2 = omega_pe^2 / h + omega_pi^2, with omega_pe = 1, the specific enthalpy
-- h = K_3(1)/K_2(1) = 4.3704 of the electrons in their inertia and omega_pi^2 = 1/4:
-- omega_0 = 0.69196 (the electrons alone: 0.47834). The step is the symmetric sequence of the
-- finite-volume solver, half of the implicit fluid-Maxwell source step on either side of the
-- transport.
--
-- Figures of merit at t = 50 (4 cells, 84 steps, omega_0 dt = 0.42): the frequency from the times
-- of the maxima of the E_x field energy is 0.68948; that of a time-centred source step of dt/2 is
-- (4 / dt) atan(omega_0 dt / 4) = 0.6895. The sum of the field energy and of the fluid energies is
-- kept to round-off (below 3e-15 of its value). This Lua run matches the C twin
-- (moments/creg/rt_sr_5m_elc_ion_plasma_osc.c) bit for bit.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler
local SrEuler = G0.Moments.Eq.SrEuler

-- Modified Bessel functions of the second kind (scaled by exp(x)) from the Gkeyll math library.
ffi = require "ffi"
ffi.cdef [[
  double gkyl_math_bessel_k_scaled(double order, double x);
]]

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index of the ions.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 4.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
n0 = 1.0 -- Number density (rest frame).
T_elc = 1.0 -- Electron temperature (units of the electron rest-mass energy).
T_ion = 0.01 -- Ion temperature.
eps_amp = 1.0e-4 -- Electron velocity (units of c).

-- Derived physical quantities (using normalized code units, c = 1).
h_enth = ffi.C.gkyl_math_bessel_k_scaled(3.0, mass_elc / T_elc) / ffi.C.gkyl_math_bessel_k_scaled(2.0, mass_elc / T_elc) -- Specific enthalpy of the electrons (Synge gas).

-- Simulation parameters.
Nx = 4 -- Cell count (x-direction).
Lx = 2.4 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons: special relativistic Euler fluid (Synge gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Electrons: special relativistic Euler fluid.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local W = 1.0 / math.sqrt(1.0 - eps_amp * eps_amp) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] of the spatial four-velocity (W eps_amp, 0, 0).
      return SrEuler.consVars(elc_euler, n0 * mass_elc, T_elc / mass_elc, W * eps_amp, 0.0, 0.0)
    end,
  },

  -- Ions: Euler fluid (HLLC fluxes), with the opposite momentum (to order eps_amp^2).
  ion = Moments.Species.new {
    charge = charge_ion, mass = mass_ion,
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      local ux = -(mass_elc * h_enth / mass_ion) * eps_amp -- Velocity.

      -- Mass density, momentum density and total energy density.
      return rho, rho * ux, 0.0, 0.0, n0 * T_ion / (gas_gamma - 1.0) + 0.5 * rho * ux * ux
    end,
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,
  }
}

-- Run application.
momentApp:run()
