-- Relaxation of two DG Euler fluids on each other and on a static neutral fluid with the collision
-- rates of the app (1x, no field): Coulomb collisions, tabulated rate coefficients and the
-- collision diagnostics. Homogeneous electrons (mass 1, charge -1, T = 1, velocity 0.3) and ions
-- (mass 16, charge 1, T = 0.5, at rest), each with density 1, and static neutrals (mass 28, density
-- 50, T = 0.25, velocity -0.1), with adiabatic index 5/3. Every species lists the other two as its
-- partners, and the rate of each pair is:
--   electrons, ions: two charged species without an entry, the Spitzer frequencies (nu_frac = 10,
--     Coulomb logarithm at the reference density 1 and temperature 1);
--   electrons, neutrals: the entry that names both, hard spheres of the cross section sigma = 0.02,
--     k = (4/3) sigma sqrt(8 T_en / (pi mu_en));
--   ions, neutrals: the entry that names the neutrals and stands for every charged species, the
--     polarization interaction, k = 2.21 pi sqrt(alpha q^2 / mu_in) with alpha = 4e-4.
-- A pair with the rate coefficient k has the exchange coefficient K = nu_frac mu n_s n_r k(T_sr),
-- with mu the reduced mass and T_sr = (m_r T_s + m_s T_r) / (m_s + m_r) the reduced temperature.
-- The functions are sampled into tables at temperatures uniform in ln(T) from 0.01 to 100 (8 for
-- the first, 256 for the second), in which ln(k) is linear in ln(T), so that both power laws are
-- exact. The collisions of the electrons with the ions and of both with the static neutrals are in
-- one implicit solve, the source step of the staggered operator split (which a run without a field
-- takes for them alone), with the rates of the time-centred state of the step (two iterations of
-- the solve, the default where the frequencies change with the temperatures). Every species writes
-- its collision diagnostics: the momentum and the energy it gained from each partner.
--
-- Figures of merit (2 cells, to t = 6, 32 steps; K_ei rises from 0.44 to 3.31 and K_en falls from
-- 20.6 to 10.5 as the electrons cool, K_in = 221.5; nu_en dt reaches 4.6 and nu_in dt 3.1): the
-- electrons and the ions end at the flow of the neutrals (u_e = u_i = -0.100000) and at T_e =
-- 0.250939 and T_i = 0.250041. The two recorded gains of every pair are opposite to round-off, and
-- the change of the momentum of the electrons and of the ions from the initial state to every step
-- equals the sum of their gains from their two partners to below 6e-14 of the initial electron
-- momentum. Their energies differ from the sums by the kinetic energy of the offsets of the momenta
-- that the staggered split writes: by at most 1.3e-3 and 2.4e-3 (of 2.2950 in all) in the first
-- steps, as the flows relax, and by 4.4e-5 at the end. The neutrals took the momentum 2.0000 and
-- the energy 1.4585; the electrons gave 0.1276 of energy to the ions and 1.0360 to the neutrals,
-- the ions 0.4226 to the neutrals. These are converged in the step: with an eighth of it the
-- electrons give 0.12766 to the ions, where the rates of the state before each step
-- (collExchangeIters = 1) give 0.1199, first order in the step (0.1266 with an eighth of it).
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space (in the Coulomb logarithm).
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
mass_ion = 16.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
mass_neut = 28.0 -- Neutral mass.
charge_neut = 0.0 -- Neutral charge.
n0 = 1.0 -- Number density of the electrons and of the ions.
n_neut = 50.0 -- Number density of the neutrals.
T_elc = 1.0 -- Electron temperature.
T_ion = 0.5 -- Ion temperature.
T_neut = 0.25 -- Neutral temperature.
u_elc = 0.3 -- Electron velocity.
u_neut = -0.1 -- Neutral velocity.
nu_frac = 10.0 -- Factor of the collision rates.
T_ref = 1.0 -- Reference temperature of the Coulomb logarithm.
sigma_en = 0.02 -- Cross section of the electrons with the neutrals (hard spheres).
alpha_pol = 4.0e-4 -- Polarizability of the neutrals (with the factor 1 / (4 pi epsilon0)).
T_lower = 0.01 -- Lowest temperature of the tables of the rate coefficients.
T_upper = 100.0 -- Highest temperature of the tables of the rate coefficients.

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 6.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (HLLC fluxes): they collide with the ions and with the neutrals.
elc_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Ions (HLLC fluxes), at rest: they collide with the electrons and with the neutrals.
ion_euler = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC }

-- Neutrals (static): the electrons and the ions collide with them.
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

  collisionRates = {
    -- Electrons with the neutrals.
    {
      between = { "elc", "neut" },
      -- Hard spheres of the cross section sigma_en: (4/3) sigma_en times the mean relative speed.
      rate = function (temp, pair)
        local mu = pair.mass[1] * pair.mass[2] / (pair.mass[1] + pair.mass[2]) -- Reduced mass.
        return (4.0 / 3.0) * sigma_en * math.sqrt(8.0 * temp / (pi * mu))
      end,
      numTemp = 8,
      tempRange = { T_lower, T_upper },
    },
    -- Every other charged species with the neutrals.
    {
      between = { G0.CollSide.Charged, "neut" },
      -- Polarization interaction (Maxwell molecules): no dependence on the temperature.
      rate = function (temp, pair)
        local mu = pair.mass[1] * pair.mass[2] / (pair.mass[1] + pair.mass[2]) -- Reduced mass.
        return 2.21 * pi * math.sqrt(alpha_pol * pair.charge[1] * pair.charge[1] / mu)
      end,
      tempRange = { T_lower, T_upper },
    },
  },

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      local rho = n0 * mass_elc -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_elc, 0.0, 0.0, n0 * T_elc / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "ion", "neut" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
      writeDiagnostics = true,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    equation = ion_euler,

    init = function (t, xn)
      local rho = n0 * mass_ion -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, 0.0, 0.0, 0.0, n0 * T_ion / (gas_gamma - 1.0)
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "neut" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
      writeDiagnostics = true,
    },
  },

  neut = Vlasov.FluidSpecies.new {
    charge = charge_neut, mass = mass_neut,
    equation = neut_euler,
    evolve = false, -- Evolve species?

    init = function (t, xn)
      local rho = n_neut * mass_neut -- Mass density.
      -- Set mass density, momentum density and total energy density.
      return rho, rho * u_neut, 0.0, 0.0, n_neut * T_neut / (gas_gamma - 1.0) + 0.5 * rho * u_neut * u_neut
    end,

    collisions = {
      numCrossCollisions = 2,
      collideWith = { "elc", "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
      writeDiagnostics = true,
    },
  },

  skipField = true,
}

vlasovApp:run()
