-- Langmuir oscillation of a relativistically hot electron-positron plasma with two special
-- relativistic Euler fluids and Maxwell's equations, the finite-volume counterpart of
-- vlasov/creg/rt_dg_sr_5m_langmuir_1x.c (c = 1). Both species are a Synge gas with three velocity
-- dimensions, rest-frame density 1 and temperature Theta = 1 (units of the rest-mass energy), and
-- are at rest but for the velocities -/+ 10^-4 cos(k x) of the electrons and the positrons, k = 2
-- pi / 20; there is no field at t = 0. The current of the counter-streaming species drives
-- a standing wave of frequency omega^2 = 2 omega_p^2 / h + c_s^2 k^2, with omega_p = 1 for one
-- species, the specific enthalpy h = K_3(1)/K_2(1) = 4.3704 of the gas in the inertia, and its
-- sound speed c_s = 0.5585: omega = 0.6989. The step is the symmetric sequence of the finite-volume
-- solver, half of the implicit fluid-Maxwell source step on either side of the transport.
--
-- Figures of merit at t = 50 (32 cells, 80 steps, omega dt = 0.44): the frequency from the times of
-- the maxima of the E_x field energy is 0.69611; that of a time-centred source step of dt/2 is
-- (4 / dt) atan(omega dt / 4) = 0.6961. The sum of the field energy and of the fluid energies tau
-- is kept to round-off (below 1e-15 of its value). This Lua run matches the C twin
-- (moments/creg/rt_sr_5m_langmuir.c) to round-off.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass = 1.0 -- Mass of the electrons and of the positrons.
charge_elc = -1.0 -- Electron charge.
charge_pos = 1.0 -- Positron charge.

n0 = 1.0 -- Rest-frame number density of each species.
T0 = 1.0 -- Temperature (units of the rest-mass energy).
eps_amp = 1.0e-4 -- Amplitude of the velocity perturbation (units of c).

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Lx = 20.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron/positron equations (Synge gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Conserved state [D, S_x, S_y, S_z, tau] of a species: uniform rest-frame density and temperature,
-- and the velocity sign eps_amp cos(2 pi x / Lx) c along x.
local function species_init(sign, xn)
  local x = xn[1]

  local vx = sign * eps_amp * math.cos(2.0 * pi * x / Lx)
  local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.

  return SrEuler.consVars(sr_euler, n0 * mass, T0 / mass, W * vx, 0.0, 0.0)
end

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
    charge = charge_elc, mass = mass,
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      return species_init(-1.0, xn)
    end,
  },

  -- Positrons.
  pos = Moments.Species.new {
    charge = charge_pos, mass = mass,
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      return species_init(1.0, xn)
    end,
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,
  }
}

-- Run application.
momentApp:run()
