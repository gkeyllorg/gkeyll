-- Plasma oscillation onto Ohm's law with static species: DG 5-moment (Euler) electrons between a
-- static ion beam and static neutrals, with the Maxwell field of the Vlasov app (1x, uniform). The
-- electrons (density 1, temperature 0.01) start at rest. The ions (m_i / m_e = 25, the same
-- density) are a static fluid with the uniform velocity u_i = 1e-4 along x, whose current drives
-- E_x (there is no field at t = 0). The neutrals (mass 100, density 1000, at rest) are a static
-- fluid, with which the electrons collide at the constant frequency nu_en = 0.4 (and nu_ne = (m_e
-- n_e / (m_n n_n)) nu_en, so that m_e n_e nu_en = m_n n_n nu_ne). A static species keeps its
-- initial state and is written in frame 0 only: the ions give the field the current of their fixed
-- state, and the collisions with the neutrals are sources of the electrons, a friction and a
-- relaxation of the internal energy. The electron velocity and the field obey
--   d u_e / dt = -(e / m_e) E_x - nu_en u_e,   d E_x / dt = e n (u_e - u_i) / epsilon_0,
-- an oscillation at omega_d = sqrt(omega_pe^2 - nu_en^2 / 4) = 0.97980 damped at nu_en / 2 = 0.2,
-- onto the state in which the electrons carry the return current, u_e = u_i, in the field of Ohm's
-- law, E_x = -(m_e nu_en / e) u_i. The fluid-field coupling is the staggered operator split with
-- the implicit fluid-Maxwell source step, in which the current of the static ions is a known
-- current and the friction is integrated exactly with the electric force at its time-centred value
-- (see rt_dg_5m_plasma_osc_cross_static_explicit_1x_ser_p1.lua for explicit sources).
--
-- Figures of merit at t = 60 (4 cells, 401 steps, nu_en dt = 0.06): u_e and E_x of every step equal
-- those of the split of the uniform state to round-off (below 1e-14 of u_i and below 2e-14 of (m_e
-- nu_en / e) u_i): the source step of (u_e, E_x) between the midpoints of consecutive steps, and
-- half a source step to the time of the output. Its oscillation decays at 0.19925 with the
-- frequency 0.97804 (the eigenvalues of the step), which the run gives to these digits (the
-- two-step recurrence of u_e). The state of Ohm's law is a steady state of the source step at any
-- dt; the run ends at u_e = 1.0000023 u_i and E_x = -1.0000162 (m_e nu_en / e) u_i, with what is
-- left of the oscillation. The electron density does not change, and the frictional heating raises
-- the electron temperature by 1.3e-5 of its value.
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
mass_neut = 100.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.
n0 = 1.0 -- Number density of the electrons and of the ions.
n_neut = 1000.0 -- Number density of the neutrals.
T0 = 0.01 -- Temperature of every species.
u_ion = 1.0e-4 -- Ion velocity.
nu_en = 0.4 -- Electron-neutral collision frequency.

-- Derived physical quantities (using normalized code units).
nu_ne = (mass_elc * n0 / (mass_neut * n_neut)) * nu_en -- Neutral-electron collision frequency.

-- Simulation parameters.
Nx = 4 -- Cell count (x-direction).
Lx = 1.8 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 60.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes), at rest: they collide with the neutrals.
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (static): a uniform beam, whose current drives the field.
ion_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Neutrals (static), at rest: the electrons collide with them.
neut_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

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
      return rho, 0.0, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "neut" },
      collideWithCrossNu = {
        {
          crossNu = function (t, xn)
            return nu_en
          end
        },
      },
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,
    evolve = false, -- Evolve species?

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_ion, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u_ion * u_ion
    end,
  },

  neut = Vlasov.FluidSpecies.new {
    charge = charge_neut, mass = mass_neut,
    equation = neut_euler,
    evolve = false, -- Evolve species?

    init = function (t, xn)
      local rho = n_neut * mass_neut -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n_neut * T0 / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      collideWithCrossNu = {
        {
          crossNu = function (t, xn)
            return nu_ne
          end
        },
      },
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
