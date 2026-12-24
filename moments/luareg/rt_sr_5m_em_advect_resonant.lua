-- Advection in specified electromagnetic fields with a special relativistic Euler fluid, the
-- finite-volume counterpart of vlasov/creg/rt_dg_sr_5m_em_advect_resonant_1x.c (uniform; c = 1):
-- an electron fluid (Synge gas with three velocity dimensions, rest-frame density 1, Theta = 0.25)
-- at rest in the external fields E_z = cos(omega t) and B_0 = 1 along x, omega = Omega_c with
-- Omega_c = q B_0 / m, the resonant case. The field itself is static, and the fluid does not feed
-- back on it. The step is the symmetric sequence of the finite-volume solver, half of the
-- implicit fluid-Maxwell source step on either side of the transport; the external field is that
-- at the middle of each half.
--
-- The fluid follows d(h u)/dt = (q / m) (E + u x B / W), with u the four-velocity, W = sqrt(1 +
-- |u|^2) and h = K_3(1/Theta)/K_2(1/Theta) on the isentrope ln(Theta
-- K_2(1/Theta)) + h/Theta - ln(D/W) = const. Integrated with the classical Runge-Kutta scheme
-- (step 2e-4), S / D = h u has the y and z components (0.348532, 0.035069) at t = 10: the drive
-- accelerates the fluid to relativistic speed, which detunes its cyclotron frequency Omega_c / (h
-- W).
--
-- Figures of merit (2 cells, 38 steps): at t = 10, S_y / D = 0.348120 and S_z / D = 0.035864,
-- errors 4.1e-4 and 7.9e-4; D does not change and the state stays uniform. This Lua run matches the
-- C twin (moments/creg/rt_sr_5m_em_advect_resonant.c) bit for bit.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
n0 = 1.0 -- Rest-frame number density.
T0 = 0.25 -- Temperature (units of the rest-mass energy).
B0 = 1.0 -- Magnetic field (along x).
omega = 1.0 -- Frequency of the electric field, in units of the cyclotron frequency.

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 4.0 * pi -- Domain size (x-direction).
cfl_frac = 1.0 / 64.0 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (Synge gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Electrons.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Conserved state [D, S_x, S_y, S_z, tau] of the gas at rest.
      return SrEuler.consVars(elc_euler, n0 * mass_elc, T0 / mass_elc, 0.0, 0.0, 0.0)
    end,
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    -- External electric field and magnetic field.
    externalFieldInit = function (t, xn)
      return 0.0, 0.0, math.cos(omega * t), B0, 0.0, 0.0
    end,

    evolve = false, -- Evolve field?
    evolveExternalField = true,
  }
}

-- Run application.
momentApp:run()
