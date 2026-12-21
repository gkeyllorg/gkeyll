-- Propagation into a plasma wave beach test for the 5-moment equations.
-- Input parameters match the initial conditions found in entry JE8 of Ammar's Simulation Journal (https://ammar-hakim.org/sj/je/je8/je8-plasmabeach.html), adapted from Section III. A. of the article:
-- D. N. Smithe (2007), "Finite-difference time-domain simulation of fusion plasmas at radiofrequency time scales",
-- Physics of Plasmas, Volume 14 (5): 056104.
-- https://pubs.aip.org/aip/pop/article/14/5/056104/929539/Finite-difference-time-domain-simulation-of-fusion
--
-- The counterpart of vlasov/creg/rt_dg_5m_mom_beach_1x.c: the plasma frequency omega_p deltaT = 25
-- (1 - x)^5 (deltaT = 0.01 / c) sits on a uniform background with omega_p deltaT = 0.025, the
-- antenna current J_y = -J_0 sin(omega_drive t) fills 1 - 1/400 < x < 1, and the upper boundary of
-- the field, next to the antenna, is absorbing (GKYL_FIELD_ABSORB). The electron fluid (1 eV, HLLC
-- flux) is held about its initial state by the applied acceleration (T_e / m_e) d ln n / dx, which
-- acts in the source step of the Strang split while the pressure gradient acts in the transport
-- step.
--
-- Figures of merit at t = 5e-9 (200 cells, 316 steps): the maximum of |E_y| is 9.09e-13 at x =
-- 0.6275, 1.93 times the amplitude mu_0 c J_0 / 800 the antenna radiates to each side in free
-- space, and |E_y| stays below 0.3% of the maximum for x < 0.483, beyond the cutoff omega_p =
-- omega_drive at x = 0.584. The residual of the hold grows with omega_p dt (up to 11.7): |E_x|
-- reaches 69.5 V/m at x = 0.0275 (omega_p dt = 10.3) and stays below 0.19 V/m for x > 0.5 (omega_p
-- dt < 0.4). The density changes by up to 3.3e-3 in the cells next to the copy boundary at x = 0
-- and by at most 2.0e-5 beyond x = 0.025.

local Moments = G0.Moments
local Euler = G0.Moments.Eq.Euler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using non-normalized physical units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
epsilon0 = 8.854187817620389850536563031710750260608e-12 -- Permittivity of free space.
mu0 = 12.56637061435917295385057353311801153679e-7 -- Permeability of free space.
mass_elc = 9.10938215e-31 -- Electron mass.
charge_elc = -1.602176487e-19 -- Electron charge.

J0 = 1.0e-12 -- Reference current density (Amps / m^3).
omega_p_floor = 0.025 -- Plasma frequency of the uniform background (times deltaT).

-- Derived physical quantities (using non-normalized physical units).
light_speed = 1.0 / math.sqrt(mu0 * epsilon0) -- Speed of light.

-- Simulation parameters.
Nx = 200 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
Lx100 = Lx / 100.0 -- Domain size over 100 (x-direction).
x_last_edge = Lx - Lx / 400.0 -- Lower edge of the antenna, which reaches the upper boundary (low density side).
cfl_frac = 0.95 -- CFL coefficient.
t_end = 5.0e-9 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

deltaT = Lx100 / light_speed -- Arbitrary constant, with units of time.
factor = deltaT * deltaT * charge_elc * charge_elc / (mass_elc * epsilon0) -- Numerical factor for calculation of electron number density.
omega_drive = pi / 10.0 / deltaT -- Drive current angular frequency.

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
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = Euler.new { gasGamma = gas_gamma, rpType = G0.EulerRP.HLLC },

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Plasma frequency profile (times deltaT), on the uniform background.
      local omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x)
      local ne = (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor) / factor -- Electron number density.
    
      local rhoe = mass_elc * ne -- Electron mass density.
      local mome_x = 0.0 -- Electron momentum density (x-direction).
      local mome_y = 0.0 -- Electron momentum density (y-direction).
      local mome_z = 0.0 -- Electron momentum density (z-direction).
      local Ee_tot = ne * (-charge_elc) / (gas_gamma - 1.0) -- Electron total energy density.
 
      return rhoe, mome_x, mome_y, mome_z, Ee_tot
    end,

    -- Applied acceleration: (T_e / m_e) d ln n / dx at T_e = 1 eV holds the initial pressure gradient.
    appliedAcceleration = function (t, xn)
      local x = xn[1]

      -- Plasma frequency profile (times deltaT) and its derivative.
      local omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x)
      local omegaPdt_x = -125.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x)
      local dlogn_dx = 2.0 * omegaPdt * omegaPdt_x / (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor)

      return (-charge_elc / mass_elc) * dlogn_dx, 0.0, 0.0
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local Ex = 0.0 -- Total electric field (x-direction).
      local Ey = 0.0 -- Total electric field (y-direction).
      local Ez = 0.0 -- Total electric field (z-direction).

      local Bx = 0.0 -- Total magnetic field (x-direction).
      local By = 0.0 -- Total magnetic field (y-direction).
      local Bz = 0.0 -- Total magnetic field (z-direction).

      return Ex, Ey, Ez, Bx, By, Bz, 0.0, 0.0
    end,

    -- Applied current function.
    appliedCurrent = function (t, xn)
      local x = xn[1]

      local app_x = 0.0 -- Applied current (x-direction).
      local app_y = 0.0
      local app_z = 0.0 -- Applied current (z-direction).

      if x > x_last_edge then
        app_y = -J0 * math.sin(omega_drive * t) -- Applied current (y-direction, right).
      else
        app_y = 0.0 -- Applied current (y-direction, left).
      end

      return app_x, app_y, app_z
    end,
    evolveAppliedCurrent = true, -- Evolve applied current.

    evolve = true, -- Evolve field?
    bcx = { lower = { type = G0.FieldBc.bcCopy }, upper = { type = G0.FieldBc.bcAbsorb } } -- Copy (lower) and absorbing (upper) boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
