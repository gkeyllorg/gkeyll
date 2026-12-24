-- Electromagnetic wave in a relativistically hot electron-positron plasma with two DG special
-- relativistic Euler fluids and the Maxwell field of the Vlasov app (1x; c = 1), the counterpart of
-- rt_dg_5m_em_wave_1x_ser_p1.lua. The transverse wave E_y = E_0 cos(k x - omega t), B_z = (k /
-- omega) E_y, with the quiver velocities v_y = -(q / (m h)) (E_0 / omega) sin(k x - omega t) of the
-- species, is an exact solution of the linearized equations with omega^2 = 2 omega_p^2 / h + c^2
-- k^2: omega_p^2 = n q^2 / (epsilon_0 m) = 1 of one species and the specific enthalpy
-- h = K_3(1)/K_2(1) = 4.3704 of the gas (Synge gas with three velocity dimensions, Theta = 1) in
-- the inertia; the pressure does not enter. With k = 1, omega = 1.207319 (a cold plasma has 1.732);
-- E_0 = 1e-3. The fluid-field coupling is the staggered operator split with the implicit
-- fluid-Maxwell source step.
--
-- Figures of merit at t = 20, 3.84 wave periods (32 cells, serendipity p1, 306 steps): the
-- projection of E_y on cos(k x) and sin(k x) has the amplitude E_0 (1 - 8.2e-4) and the phase error
-- 1.4e-2 rad. The relative L2 errors are 2.6e-2 (E_y), 3.2e-2 (B_z) and 1.8e-2 (electron S_y / (D
-- h)). The total energy of the written state (field plus the fluid energies tau) changes by at most
-- 5.9e-4 of the initial field energy: the written state, the mean of the states before and after
-- the source step of the output, leaves out the energy of the oscillation between them
-- (x-op_split_energy.gkyl, column 1: at most 1.3e-3 of the initial field energy, of the order of
-- (omega dt/2)^2 of the energy of the wave).
local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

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
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (Synge gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Positrons (Synge gas, HLLC fluxes).
pos_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass,
    equation = elc_euler,

    init = function (t, xn)
      local x = xn[1]

      -- Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
      local vy = -(charge_elc / (mass * h_enth)) * (E0 / omega) * math.sin(k * x)
      local W = 1.0 / math.sqrt(1.0 - vy * vy) -- Lorentz factor.
      return SrEuler.consVars(elc_euler, n0 * mass, T0 / mass, 0.0, W * vy, 0.0)
    end,
  },

  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass,
    equation = pos_euler,

    init = function (t, xn)
      local x = xn[1]

      -- Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
      local vy = -(charge_pos / (mass * h_enth)) * (E0 / omega) * math.sin(k * x)
      local W = 1.0 / math.sqrt(1.0 - vy * vy) -- Lorentz factor.
      return SrEuler.consVars(pos_euler, n0 * mass, T0 / mass, 0.0, W * vy, 0.0)
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      local x = xn[1]

      -- Set electric field, magnetic field and correction potentials.
      return 0.0, E0 * math.cos(k * x), 0.0, 0.0, 0.0, (k / omega) * E0 * math.cos(k * x), 0.0, 0.0
    end,
  },
}

vlasovApp:run()
