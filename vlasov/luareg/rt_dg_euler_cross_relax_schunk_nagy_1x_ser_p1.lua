-- Relaxation of electrons and O+ ions on static neutral fluids with the stored rate coefficients of
-- Schunk and Nagy (1x, no field, SI units). Homogeneous electrons and ions (density 1e11 m^-3, 0.1
-- eV, velocities 2e4 and 200 m/s) and three static neutral species at rest at 0.07 eV: N2, O2 and O
-- with the densities 3.124e16, 2.750e15 and 1.780e16 m^-3. The electrons and the ions list the
-- three neutral species as their partners (not each other), and the collision rates of the app give
-- each pair a stored rate coefficient (gkyl_coll_rate_data.h): the fits of the electron-neutral
-- collision frequencies, the polarization interaction for O+ with N2 and O2, and resonant charge
-- exchange for O+ with O. The app samples each at 256 temperatures from 100 to 5000 K, between
-- which ln(k) is linear in ln(T). The collisions with the static species are sources of the
-- electrons and of the ions, a friction and a relaxation of the internal energy, integrated exactly
-- in the source steps of the staggered operator split (which a run without a field takes for them
-- alone), with the rates of the state before each step, and the electrons and the ions write their
-- collision diagnostics.
--
-- Figures of merit (2 cells, to t = 5 ms, 34 steps). The collision frequencies at the start are,
-- with N2, O2 and O, 726.1, 37.96 and 89.66 1/s for the electrons (853.7 in all, at most 0.132 per
-- step) and 21.39, 1.832 and 13.41 1/s for the ions (36.63 in all). The flow and the temperature of
-- each species at every step equal those of the source steps of the uniform state with the
-- collision frequencies of Schunk and Nagy written in their own units (cm^-3, K): to round-off
-- through the same table (below 2e-13 for the electrons; below 5e-14 for the ions with e^2 / (4 pi
-- epsilon_0) of the app, 1.5e-8 with the charge in esu), and to 7e-7 (electrons) and 2e-9 (ions)
-- with the frequencies themselves, the error of the table. The electrons end at 1.3678e-2 of their
-- velocity and 0.100752 eV, the ions at 0.83290 of theirs and 0.096174 eV. The changes of the
-- momentum and of the energy of each species equal the sums of its recorded gains from the three
-- neutral species to round-off (below 2e-14): the electrons lost 0.83886, 0.04384 and 0.10362 of
-- their momentum to N2, O2 and O, the ions 0.09775, 0.00837 and 0.06098.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Physical constants (SI units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_elc = 9.10938215e-31 -- Electron mass.
charge_elc = -1.602176487e-19 -- Electron charge.
amu = 1.660539e-27 -- Atomic mass unit.
mass_ion = 15.999 * amu -- Ion mass (O+).
charge_ion = 1.602176487e-19 -- Ion charge.
mass_n2 = 28.014 * amu -- Mass of N2.
mass_o2 = 31.998 * amu -- Mass of O2.
mass_o = 15.999 * amu -- Mass of O.
charge_neut = 0.0 -- Neutral charge.
n0 = 1.0e11 -- Number density of the electrons and of the ions.
n_n2 = 3.124e16 -- Number density of N2.
n_o2 = 2.750e15 -- Number density of O2.
n_o = 1.780e16 -- Number density of O.
T0 = 0.1 * charge_ion -- Temperature of the electrons and of the ions (0.1 eV).
T_neut = 0.07 * charge_ion -- Temperature of the neutrals (0.07 eV).
u_elc = 2.0e4 -- Electron velocity.
u_ion = 2.0e2 -- Ion velocity.

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 160.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 5.0e-3 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes): they collide with the three neutral species.
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (HLLC fluxes): they collide with the three neutral species.
ion_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- N2 (static): the electrons and the ions collide with it.
n2_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- O2 (static): the electrons and the ions collide with it.
o2_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- O (static): the electrons and the ions collide with it.
o_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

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

  -- Rate coefficients of the collisions with the neutrals (Schunk and Nagy).
  collisionRates = {
    { between = { "elc", "n2" }, rateData = G0.SchunkNagy.ElcN2 },
    { between = { "elc", "o2" }, rateData = G0.SchunkNagy.ElcO2 },
    { between = { "elc", "o" }, rateData = G0.SchunkNagy.ElcO },
    { between = { "ion", "n2" }, rateData = G0.SchunkNagy.IonN2 },
    { between = { "ion", "o2" }, rateData = G0.SchunkNagy.IonO2 },
    { between = { "ion", "o" }, rateData = G0.SchunkNagy.OpO },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      local rho = n0 * mass_elc -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_elc, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc
    end,

    collisions = {
      numCrossCollisions = 3,
      collideWith = { "n2", "o2", "o" },
      writeDiagnostics = true,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_ion, 0.0, 0.0, n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u_ion * u_ion
    end,

    collisions = {
      numCrossCollisions = 3,
      collideWith = { "n2", "o2", "o" },
      writeDiagnostics = true,
    },
  },

  n2 = Vlasov.FluidSpecies.new {
    charge = charge_neut, mass = mass_n2,
    equation = n2_euler,
    evolve = false, -- Evolve species?

    init = function (t, xn)
      local rho = n_n2 * mass_n2 -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n_n2 * T_neut / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "ion" },
    },
  },

  o2 = Vlasov.FluidSpecies.new {
    charge = charge_neut, mass = mass_o2,
    equation = o2_euler,
    evolve = false, -- Evolve species?

    init = function (t, xn)
      local rho = n_o2 * mass_o2 -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n_o2 * T_neut / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "ion" },
    },
  },

  o = Vlasov.FluidSpecies.new {
    charge = charge_neut, mass = mass_o,
    equation = o_euler,
    evolve = false, -- Evolve species?

    init = function (t, xn)
      local rho = n_o * mass_o -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n_o * T_neut / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "ion" },
    },
  },

  skipField = true,
}

vlasovApp:run()
