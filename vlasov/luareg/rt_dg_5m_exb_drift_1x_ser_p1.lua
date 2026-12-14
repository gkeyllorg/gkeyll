-- E x B drift of two DG 5-moment (Euler) fluids in external fields at time steps much longer than
-- the cyclotron period (1x, uniform). The fields are external and static: B = 300 along z, E_perp =
-- 150 along y, so that the drift velocity is v_E = E_perp / B = 0.5 along x, and E_par = 0.025
-- along z. The electrons (mass 1) start at the drift and the ions (mass 25) at rest; both have
-- density 1 and temperature 1. The fluid-field coupling is the implicit source step of the
-- staggered operator split (implicit midpoint at the nodes): across B it turns the velocity about
-- the drift, along B it applies the acceleration (q / m) E_par.
--
-- Figures of merit (2 cells, to t = 20, 108 steps, Omega_c dt = 41 to 56 for the electrons and 1.6
-- to 2.2 for the ions): the electrons stay at the drift, with |u_perp - v_E| below 2e-14 v_E, and
-- the ions gyrate about it, with |u_perp - v_E| = v_E to round-off (below 5e-14 v_E). Both follow
-- u_z = (q / m) E_par t to round-off (below 2e-14), ending at -0.5 and 0.02. The densities do not
-- change and the pressures change by less than 2e-13 of their values.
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
T0 = 1.0 -- Temperature of both species.
B0 = 300.0 -- Magnetic field (along z).
v_drift = 0.5 -- E x B drift velocity (along x).
E_par = 0.025 -- Electric field along the magnetic field.

-- Derived physical quantities (using normalized code units).
E_perp = v_drift * B0 -- Electric field across the magnetic field (along y).

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 2.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes), at the E x B drift.
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (HLLC fluxes), at rest.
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
      return rho, rho * v_drift, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * v_drift * v_drift
    end,
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0)
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    externalFieldInit = function (t, xn)
      -- Set external electric field and magnetic field.
      return 0.0, E_perp, E_par, 0.0, 0.0, B0
    end,

    evolve = false, -- Evolve field?
  },
}

vlasovApp:run()
