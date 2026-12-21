-- Filamentation (Weibel) instability of cold relativistic electron beams with special
-- relativistic Euler fluids and Maxwell's equations, the finite-volume counterpart of
-- vlasov/creg/rt_dg_sr_5m_weibel_1x.c (c = 1). Two electron beams (RC equation of state, Theta =
-- 1e-4) of velocities +/- 0.9 along z (Lorentz factor W = 2.294), each with half of the density
-- n0 = 1 in the laboratory frame. The ions are a neutralizing background that does not move and
-- is not a species of the run: the solver takes its charge from div(E) of the initial condition.
-- The transverse mode (E_z, B_y) with the wave vector k along x, across the beams, obeys omega^4
-- - omega^2 (k^2 + omega_p^2 / W^3) - omega_p^2 k^2 v^2 / W = 0 with omega_p = 1, and grows at
-- the rate 0.51230 for k = 1. The field B_y = 1e-6 cos(k x) seeds it. The step is the symmetric
-- sequence of the finite-volume solver, half of the implicit fluid-Maxwell source step on either
-- side of the transport.
--
-- Figures of merit (32 cells, to t = 25, 128 steps): the amplitude of B_y grows at the rate
-- 0.51162, half of the slope of the logarithm of the B_y field energy over 15 <= t <= 25. The sum
-- of the field energy and of the fluid energies tau changes by 8.3e-8 of its value. This Lua run
-- matches the C twin (moments/creg/rt_sr_5m_weibel.c) to round-off amplified by the instability:
-- below 1e-7 of the largest field at the end, with the same growth rate (the app takes the species
-- in the order of their names, the C input in the other one).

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
B_seed = 1.0e-6 -- Amplitude of the magnetic field that seeds the instability.
k = 1.0 -- Wavenumber.

-- Derived physical quantities (using normalized code units, c = 1).
W_beam = 1.0 / math.sqrt(1.0 - v_beam * v_beam) -- Lorentz factor of the beams.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Lx = 2.0 * pi / k -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 25.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 500 -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron beam along +z (RC equation of state, HLLC fluxes).
elc_u_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }
-- Electron beam along -z (RC equation of state, HLLC fluxes).
elc_d_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Electron beam along +z.
  elc_u = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_u_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Conserved state [D, S_x, S_y, S_z, tau] of the spatial four-velocity (0, 0, W_beam v_beam).
      return SrEuler.consVars(elc_u_euler, 0.5 * n0 * mass_elc / W_beam, T0 / mass_elc, 0.0, 0.0, W_beam * v_beam)
    end,
  },

  -- Electron beam along -z.
  elc_d = Moments.Species.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_d_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Conserved state [D, S_x, S_y, S_z, tau] of the spatial four-velocity (0, 0, -W_beam v_beam).
      return SrEuler.consVars(elc_d_euler, 0.5 * n0 * mass_elc / W_beam, T0 / mass_elc, 0.0, 0.0, -W_beam * v_beam)
    end,
  },

  -- Field.
  field = Moments.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Electric field, magnetic field and correction potentials.
      return 0.0, 0.0, 0.0, 0.0, B_seed * math.cos(k * x), 0.0, 0.0, 0.0
    end,
  }
}

-- Run application.
momentApp:run()
