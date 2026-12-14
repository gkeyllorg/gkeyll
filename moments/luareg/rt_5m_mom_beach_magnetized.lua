-- Propagation into a plasma wave beach for the 5-moment equations in a magnetic field along the
-- direction of propagation: the magnetized counterpart of moments/creg/rt_5m_mom_beach.c with the
-- parameters of vlasov/creg/rt_pkpm_beach_1x.c, and the counterpart of
-- vlasov/creg/rt_dg_5m_mom_beach_magnetized_1x.c. The plasma frequency omega_p deltaT = 25 (1 -
-- x)^5 (deltaT = 0.01 / c) sits on a uniform background with omega_p deltaT = 0.025, and the
-- antenna current J_y = -J_0 sin(omega_drive t) on 1 - 1/400 < x < 1 drives a wave with
-- omega_drive deltaT = pi / 10 into the density gradient. The external field B_x gives Omega_ce =
-- 0.5 omega_drive: the wave splits into its two circular polarizations, with the cutoff of the
-- right-handed one at x = 0.612 (omega_p^2 = omega (omega - Omega_ce)) and of the left-handed one
-- at x = 0.566 (omega_p^2 = omega (omega + Omega_ce)), and its plane of polarization rotates. J_0
-- is such that the wave the antenna radiates to each side in free space has a magnetic field of
-- 0.02 B_x. The upper boundary of the field, next to the antenna, is absorbing
-- (GKYL_FIELD_ABSORB). The electron fluid (1 eV, HLLC flux) is held about its initial state by the
-- applied acceleration (T_e / m_e) d ln n / dx, which acts in the source step of the Strang split
-- while the pressure gradient acts in the transport step.
--
-- Figures of merit at t = 5e-9 (200 cells, 316 steps): the maximum of |E_perp| = sqrt(E_y^2 +
-- E_z^2) is 2.74e5 V/m at x = 0.6275, 1.71 times the amplitude mu_0 c J_0 / 800 the antenna
-- radiates to each side in free space; the maxima of |E_y| and |E_z| are 1.31 and 1.17 times that
-- amplitude. In the wave E_x reaches 3.2e3 V/m and the density changes by up to 2.7% (at x =
-- 0.8075). For x < 0.3 the residual of the hold dominates, as in moments/creg/rt_5m_mom_beach.c:
-- |E_x| reaches 69.5 V/m at x = 0.0275 (omega_p dt = 10.3), and the density changes by up to 3.3e-3
-- in the cells next to the copy boundary at x = 0 and by at most 4.7e-7 for 0.05 < x < 0.3.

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

omega_c_frac = 0.5 -- Electron cyclotron frequency over the drive frequency.
dB_B0 = 0.02 -- Amplitude of the wave the antenna radiates in free space, over B0.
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

B0 = omega_c_frac * omega_drive * mass_elc / math.abs(charge_elc) -- External magnetic field.
-- A current sheet of width Lx - x_last_edge radiates B = mu0 J0 (Lx - x_last_edge) / 2 to each
-- side in free space.
J0 = 2.0 * dB_B0 * B0 / (mu0 * (Lx - x_last_edge)) -- Antenna current density.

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

    -- External field function.
    externalFieldInit = function (t, xn)
      return 0.0, 0.0, 0.0, B0, 0.0, 0.0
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
