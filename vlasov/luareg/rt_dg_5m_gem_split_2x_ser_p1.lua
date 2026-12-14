-- Geospace Environment Modeling (GEM) magnetic reconnection challenge with four DG 5-moment (Euler)
-- fluids and the Maxwell field of the Vlasov app (2x): rt_dg_5m_gem_2x with the electrons and the
-- ions each split into the plasma that starts above the current sheet and the plasma that starts
-- below it. The two populations of a species meet in the exhaust, where they enter from opposite
-- sides along the reconnected field; as separate fluids, coupled only through the field, they can
-- stream through each other, which one fluid per species cannot represent. It is also the test of
-- the implicit fluid-Maxwell source step with more than two species.
--
-- The upper (lower) population of a species is the fraction f = 1/2 +- (1/2 - split_floor) tanh^3(y
-- / split_width) of the Harris sheet and its background, at their temperature, with split_width = 2
-- lambda = 1 d_i and split_floor = 0.05. Each population is in force balance on its own: besides
-- the drift of the sheet it carries its diamagnetic drift, u_z = T (df/dy) / (q f B_x). The
-- fractions add up to 1 and the two diamagnetic currents cancel, so the density, the pressure and
-- the current of each species, and with them the field, are those of rt_dg_5m_gem_2x at t = 0. The
-- cube makes df/dy vanish at the null of B_x as B_x^2, so the drift is finite there, where the
-- populations are equal.
--
-- Figures of merit at t = 25 / Omega_ci (64 x 32 cells, serendipity p1, 4167 steps): the
-- reconnected flux int |B_y(x, y = 0)| dx / 2 grows from 0.0200 to 0.127 and the field energy
-- falls from 1.511 to 1.28, while the total energy (field plus fluid kinetic and internal energy)
-- changes by less than 1e-5 of its value. In the exhaust the lower population moves up through the
-- upper one: in the cells where the densities of the two differ by less than 10%, u_y(lower) -
-- u_y(upper) reaches 0.34 v_A for the ions and stays below 0.16 v_A for the electrons (cell
-- averages). Away from the exhaust the populations stay apart: the upper one is 0.75 (ions) and
-- 0.76 (electrons) of the density above the midplane and 0.25 and 0.24 of that below it. The C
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

split_width = 2.0 * lambda -- Width of the layer in which the upper and lower populations overlap.
split_floor = 0.05 -- Fraction of a population far on the other side of the sheet.

-- Derived physical quantities (using normalized code units).
Ti_frac = Ti_over_Te / (1.0 + Ti_over_Te) -- Fraction of total temperature from ions.
Te_frac = 1.0 / (1.0 + Ti_over_Te) -- Fraction of total temperature from electrons.
T_tot = beta * (B0 * B0) / 2.0 / n0 -- Total temperature.
omega_ci = math.abs(charge_ion * B0 / mass_ion) -- Ion cyclotron frequency.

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

-- One of the two populations of a species: the plasma that starts above the sheet (side = 1) or
-- below it (side = -1), the fraction f = 1/2 + side (1/2 - split_floor) tanh^3(y / split_width) of
-- the Harris sheet and its background, at their temperature. Each population is in force balance
-- on its own, T d(n f)/dy = q n f u_z B_x, with the drift of the sheet plus its own diamagnetic
-- drift, T (df/dy) / (q f B_x): the fractions add up to 1 and the two extra currents cancel, so the
-- density, the pressure and the current of the species are those of the sheet. The cube keeps
-- the extra drift finite at the null of B_x, where the two populations are equal.
local function population_init(xn, mass, charge, T_frac, side)
  local y = xn[2]

  local sech_sq = (1.0 / math.cosh(y / lambda)) * (1.0 / math.cosh(y / lambda)) -- Hyperbolic secant squared.

  local n = n0 * (sech_sq + nb_over_n0) -- Total number density of the species.
  local Jz = -(B0 / lambda) * sech_sq -- Total current density (z-direction).

  -- Fraction of the species in this population, and its derivative divided by tanh(y / lambda)
  -- (the profile of B_x); at the null tanh^2(y / split_width) / tanh(y / lambda) takes its limit
  -- y lambda / split_width^2.
  local tanh_split = math.tanh(y / split_width)
  local sech_sq_split = (1.0 / math.cosh(y / split_width)) * (1.0 / math.cosh(y / split_width))
  local frac = 0.5 + side * (0.5 - split_floor) * tanh_split * tanh_split * tanh_split
  local tanh_ratio = y * lambda / (split_width * split_width)
  if math.abs(y) > 1.0e-6 * lambda then
    tanh_ratio = tanh_split * tanh_split / math.tanh(y / lambda)
  end
  local dfrac_over_tanh = side * (0.5 - split_floor) * (3.0 / split_width) * tanh_ratio * sech_sq_split

  local rho = frac * n * mass -- Mass density.
  -- Momentum density (z-direction): the share of the current of the sheet and the diamagnetic
  -- current of the fraction.
  local mom_z = (mass / charge) * (frac * Jz * T_frac + n * T_tot * T_frac * dfrac_over_tanh / B0)

  return rho, 0.0, 0.0, mom_z, frac * n * T_tot * T_frac / (gas_gamma - 1.0) + 0.5 * mom_z * mom_z / rho
end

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

  -- The upper and lower populations of each species.
  elc_lower = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      return population_init(xn, mass_elc, charge_elc, Te_frac, -1.0)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  elc_upper = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      return population_init(xn, mass_elc, charge_elc, Te_frac, 1.0)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  ion_lower = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      return population_init(xn, mass_ion, charge_ion, Ti_frac, -1.0)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  ion_upper = Vlasov.FluidSpecies.new {
    charge = charge_ion, mass = mass_ion,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).
    equation = Euler.new { gasGamma = gas_gamma },

    init = function (t, xn)
      return population_init(xn, mass_ion, charge_ion, Ti_frac, 1.0)
    end,

    bcy = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } },
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,
    mgnErrorSpeedFactor = 1.0,

    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local Bxb = B0 * math.tanh(y / lambda) -- Magnetic field of the current sheet.

      -- Current sheet plus the perturbation.
      local Bx = Bxb - psi0 * (pi / Ly) * math.cos(2.0 * pi * x / Lx) * math.sin(pi * y / Ly)
      local By = psi0 * (2.0 * pi / Lx) * math.sin(2.0 * pi * x / Lx) * math.cos(pi * y / Ly)

      return 0.0, 0.0, 0.0, Bx, By, 0.0, 0.0, 0.0
    end,

    bcy = { lower = { type = G0.FieldBc.bcPECWall }, upper = { type = G0.FieldBc.bcPECWall } },
  },
}

vlasovApp:run()
