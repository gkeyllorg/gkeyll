-- Collisional plasma oscillation of an electron-ion plasma with two DG 5-moment (Euler) fluids and
-- the Maxwell field of the Vlasov app (1x, uniform), the Newtonian counterpart of
-- rt_dg_sr_5m_plasma_osc_cross_1x_ser_p1.lua. Electrons and ions (m_i / m_e = 25) have density 1,
-- temperature 0.01 and the uniform velocities 1e-4 and -4e-6 along x (no net momentum); there is no
-- field at t = 0. Their current drives an oscillation of E_x at omega_0^2 = omega_pe^2 + omega_pi^2
-- = 1.04, which the collisions between the species damp through the friction (with the Spitzer
-- frequencies, in the implicit source step with the field): the relative velocity decays at
--   nu = nu_ei (1 + m_e / m_i) = 0.08781,
--   nu_ei = nu_frac alpha_E (m_e + m_i) / (2 m_e) n / (T / m_e + T / m_i)^(3/2) = 0.08444,
--   alpha_E = q^4 ln(Lambda) / (6 pi sqrt(pi / 2) epsilon_0^2 m_e m_i) = 3.444e-3,
-- with nu_frac = 0.002 and ln(Lambda) = 2.0342 at the reference density 1 and temperature 1, so
-- that the field energy decays at nu and the frequency is omega_d = sqrt(omega_0^2 - nu^2 / 4) =
-- 1.01886. The fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell
-- source step.
--
-- Figures of merit at t = 50 (4 cells, 334 steps, nu dt = 0.0132): the maxima of the E_x field
-- energy decay at the rate 0.087303 and the frequency from the times of the maxima is 1.01689:
-- 0.087303 and 1.01690 for the time-centred source step, exp(s dt) = (1 + z dt / 2) / (1 - z dt /
-- 2) with z = -nu / 2 + i omega_d. The energy of the staggered state, the field energy and the
-- fluid energies (x-op_split_energy.gkyl, column 0) less the change at the step changes (column 3),
-- changes by less than 6e-14 of its value (round-off). The written field and fluid energies, those
-- of the time-centred state, are lower by the energy of the oscillation the source step does not
-- resolve (column 1), at most 1.0e-9 of the total (the largest field energy is 8.2e-9). The
-- densities do not change.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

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
eps_amp = 1.0e-4 -- Electron velocity.
nu_frac = 0.002 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.

-- Simulation parameters.
Nx = 4 -- Cell count (x-direction).
Lx = 1.8 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes): they collide with the ions (Spitzer frequencies).
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (HLLC fluxes), with the opposite momentum.
ion_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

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
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      local rho = n0 * mass_elc -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * eps_amp, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * eps_amp * eps_amp
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      local ux = -(mass_elc / mass_ion) * eps_amp -- Velocity.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * ux, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * ux * ux
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,
  },
}

vlasovApp:run()
