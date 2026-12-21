-- Two-stream instability of cold relativistic electron beams with special relativistic Euler
-- fluids and Maxwell's equations, the finite-volume counterpart of
-- vlasov/creg/rt_dg_sr_5m_twostream_1x.c (c = 1). Two electron beams (RC equation of state, Theta
-- = 1e-4) of velocities +/- 0.9 along x (Lorentz factor W = 2.294), each with half of the density
-- n0 = 1 in the laboratory frame. The ions are a neutralizing background that does not move and
-- is not a species of the run: the solver takes its charge from div(E) of the initial condition.
-- The electrostatic modes obey 1 = omega_b^2 [1 / (omega - k v)^2 + 1 / (omega + k v)^2], with
-- omega_b^2 = n0 q^2 / (2 epsilon_0 m W^3) the plasma frequency of a beam with its longitudinal
-- mass W^3 m: the mode of the domain, k v = (sqrt(3) / 2) omega_b, grows fastest, at the rate
-- omega_b / 2 = 0.10175. The velocities of both beams are perturbed by 1e-6 cos(k x), and there
-- is no field at t = 0. The step is the symmetric sequence of the finite-volume solver, half of
-- the implicit fluid-Maxwell source step on either side of the transport.
--
-- Figures of merit (64 cells, to t = 90, 180 steps): the amplitude of E_x grows at the rate
-- 0.10182, half of the slope of the logarithm of the E_x field energy over 60 <= t <= 90. The sum
-- of the field energy and of the fluid energies tau changes by 3.7e-12 of its value. This Lua run
-- matches the C twin (moments/creg/rt_sr_5m_twostream.c) to round-off amplified by the instability:
-- below 2e-7 of the largest field at the end, with the same growth rate (the app takes the species
-- in the order of their names, the C input in the other one, and the initial conditions differ in
-- the last digit).

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
n0 = 1.0 -- Density of the neutralizing background; each beam has half of it in the laboratory frame.
T0 = 1.0e-4 -- Temperature (units of the electron rest-mass energy).
v_beam = 0.9 -- Beam velocity (units of c).
eps_amp = 1.0e-6 -- Amplitude of the velocity perturbation (units of c).

-- Derived physical quantities (using normalized code units, c = 1).
W_beam = 1.0 / math.sqrt(1.0 - v_beam * v_beam) -- Lorentz factor of the beams.
omega_b = math.sqrt(0.5 * n0 * charge_elc * charge_elc / (epsilon0 * mass_elc * W_beam * W_beam * W_beam)) -- Plasma frequency of a beam with its longitudinal mass.
k = 0.5 * math.sqrt(3.0) * omega_b / v_beam -- Wavenumber of the fastest-growing mode.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Lx = 2.0 * pi / k -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 90.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 900 -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron beam along +x (RC equation of state, HLLC fluxes).
elc_r_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }
-- Electron beam along -x (RC equation of state, HLLC fluxes).
elc_l_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Electron beam along +x.
  elc_r = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_r_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Beam velocity with the perturbation that seeds the instability.
      local vx = v_beam + eps_amp * math.cos(k * x)
      local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] of the uniform laboratory-frame density n0 / 2.
      return SrEuler.consVars(elc_r_euler, 0.5 * n0 * mass_elc / W, T0 / mass_elc, W * vx, 0.0, 0.0)
    end,
  },

  -- Electron beam along -x.
  elc_l = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_l_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Beam velocity with the perturbation that seeds the instability.
      local vx = -v_beam + eps_amp * math.cos(k * x)
      local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] of the uniform laboratory-frame density n0 / 2.
      return SrEuler.consVars(elc_l_euler, 0.5 * n0 * mass_elc / W, T0 / mass_elc, W * vx, 0.0, 0.0)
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
