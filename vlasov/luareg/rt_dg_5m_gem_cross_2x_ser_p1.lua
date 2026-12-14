-- Geospace Environment Modeling (GEM) magnetic reconnection challenge with collisions between the
-- species: the input of rt_dg_5m_gem_2x_ser_p1.lua (two DG 5-moment fluids and the Maxwell field of
-- the Vlasov app, 2x) with the momentum and energy exchange between the electrons and the ions with
-- the Spitzer frequencies (one backward-Euler step in each SSP-RK3 stage), whose friction is the
-- resistivity of the plasma, and with the resistive electric field at t = 0. With nu_frac = 0.005
-- and the Coulomb logarithm at the reference density n0 and temperature m_e c^2, the resistivity
-- eta = m_e nu_ei / (n e^2), with nu_ei = nu_frac alpha_E (m_e + m_i) / (2 m_e) n / (T_e / m_e +
-- T_i / m_i)^(3/2), is 1.63e-3 at t = 0 (0.016 mu_0 v_A d_i; uniform, as the temperatures are), and
-- the field starts at E_z = eta J_z, whose force on each species balances the friction. In the cell
-- averages of the midplane nu_ei is 0.042 at t = 0 (the electron cyclotron frequency is 2.5) and
-- 0.002 to 0.009 at the end, as the electrons heat.
--
-- Figures of merit at t = 25 / Omega_ci (64 x 32 cells, serendipity p1, 4167 steps): the internal
-- energy of the electrons rises from 0.114 to 0.266 (0.145 without collisions,
-- rt_dg_5m_gem_2x_ser_p1.lua: the friction heats the electrons) and the field energy falls from
-- 1.511 to 1.297 (1.280 without). The total energy (field plus fluid kinetic and internal energy)
-- changes by less than 1e-5 of its value, and the masses by less than 1e-12 (round-off). The
-- reconnected flux int |B_y(x, y = 0)| dx / 2 grows from 0.0200 to 0.1036 (0.1277 without); the C
-- input gives the same figures.
local Vlasov = G0.Vlasov
local Euler = G0.Vlasov.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_ion = 1.0 -- Ion mass.
charge_ion = 1.0 -- Ion charge.
mass_elc = 1.0 / 25.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.

di = 1.0 -- Ion skin depth.
n0 = 1.0 -- Reference in-plane number density.
nb_over_n0 = 0.2 -- Background number density / reference number density.
B0 = 0.1 -- Reference magnetic field strength.
Ti_over_Te = 5.0 -- Ion temperature / electron temperature.
beta = 1.0 -- Total plasma beta.

lambda = 0.5 * di -- Current sheet width.
psi0 = 0.1 * B0 * di -- Reference magnetic scalar potential.
nu_frac = 0.005 -- Factor of the collision rates.
T_ref = mass_elc -- Reference temperature of the Coulomb logarithm.
-- Coulomb logarithm at the reference density n0 and temperature T_ref (the value the app computes).
ln_Lambda = 2.3384647734e-3

-- Derived physical quantities (using normalized code units).
Ti_frac = Ti_over_Te / (1.0 + Ti_over_Te) -- Fraction of total temperature from ions.
Te_frac = 1.0 / (1.0 + Ti_over_Te) -- Fraction of total temperature from electrons.
T_tot = beta * (B0 * B0) / 2.0 / n0 -- Total temperature.
omega_ci = math.abs(charge_ion * B0 / mass_ion) -- Ion cyclotron frequency.
-- Constant of the Spitzer frequencies,
-- nu_ei = nu_frac alpha_E (m_e + m_i) / (2 m_e) n / (v_te^2 + v_ti^2)^(3/2).
alpha_E = charge_elc * charge_elc * charge_ion * charge_ion * ln_Lambda /
  (6.0 * pi * math.sqrt(0.5 * pi) * epsilon0 * epsilon0 * mass_elc * mass_ion)
vt_sq = T_tot * Te_frac / mass_elc + T_tot * Ti_frac / mass_ion -- v_te^2 + v_ti^2.
-- Resistivity of the collisions at t = 0, m_e nu_ei / (n e^2): uniform, as the temperatures are.
eta = nu_frac * alpha_E * (mass_elc + mass_ion) /
  (2.0 * charge_elc * charge_elc * vt_sq * math.sqrt(vt_sq))

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Lx = 25.6 * di -- Domain size (x-direction).
Ly = 12.8 * di -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 25.0 / omega_ci -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 100 -- Number of times to calculate field energy.
integrated_mom_calcs = 100 -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx, -0.5 * Ly },
  upper = { 0.5 * Lx, 0.5 * Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- The species collide with each other (Spitzer frequencies).
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      local y = xn[2]

      local sech_sq = (1.0 / math.cosh(y / lambda)) * (1.0 / math.cosh(y / lambda)) -- Hyperbolic secant squared.

      local n = n0 * (sech_sq + nb_over_n0) -- Total number density.
      local Jz = -(B0 / lambda) * sech_sq -- Total current density (z-direction).

      local rho = n * mass_elc -- Mass density.
      local mom_z = (mass_elc / charge_elc) * Jz * Te_frac -- Momentum density (z-direction).

      return rho, 0.0, 0.0, mom_z, n * T_tot * Te_frac / (gas_gamma - 1.0) + 0.5 * mom_z * mom_z / rho
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "ion" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  ion = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      local y = xn[2]

      local sech_sq = (1.0 / math.cosh(y / lambda)) * (1.0 / math.cosh(y / lambda)) -- Hyperbolic secant squared.

      local n = n0 * (sech_sq + nb_over_n0) -- Total number density.
      local Jz = -(B0 / lambda) * sech_sq -- Total current density (z-direction).

      local rho = n * mass_ion -- Mass density.
      local mom_z = (mass_ion / charge_ion) * Jz * Ti_frac -- Momentum density (z-direction).

      return rho, 0.0, 0.0, mom_z, n * T_tot * Ti_frac / (gas_gamma - 1.0) + 0.5 * mom_z * mom_z / rho
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },

    collisions = {
      numCrossCollisions = 1,
      collideWith = { "elc" },
      nuFrac = nu_frac,
      n0 = n0, T0 = T_ref, hbar = 1.0, epsilon0 = epsilon0,
    },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local Bxb = B0 * math.tanh(y / lambda) -- Magnetic field of the current sheet.
      local sech_sq = (1.0 / math.cosh(y / lambda)) * (1.0 / math.cosh(y / lambda)) -- Hyperbolic secant squared.
      local Jz = -(B0 / lambda) * sech_sq -- Total current density (z-direction).

      -- Current sheet plus the perturbation.
      local Bx = Bxb - psi0 * (pi / Ly) * math.cos(2.0 * pi * x / Lx) * math.sin(pi * y / Ly)
      local By = psi0 * (2.0 * pi / Lx) * math.sin(2.0 * pi * x / Lx) * math.cos(pi * y / Ly)

      -- The resistive electric field of the current sheet, whose force on each species balances the
      -- friction.
      return 0.0, 0.0, eta * Jz, Bx, By, 0.0, 0.0, 0.0
    end,

    bcy = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  },
}

vlasovApp:run()
