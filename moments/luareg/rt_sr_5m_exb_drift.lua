-- E x B drift of two special relativistic Euler fluids in external fields at time steps much
-- longer than the cyclotron period, the finite-volume counterpart of
-- vlasov/creg/rt_dg_sr_5m_exb_drift_1x.c (uniform; c = 1). The fields are external and static: B
-- = 800 along z and E = 400 along y, so that the drift velocity is v_E = E / B = 0.5 along x.
-- Electrons and positrons have the RC equation of state, rest-frame density 1 and temperature
-- Theta = 1 (specific enthalpy h = 4.4); the electrons start at the drift (Lorentz factor W =
-- 1.155) and the positrons at rest. The step is the symmetric sequence of the finite-volume
-- solver, half of the implicit fluid-Maxwell source step on either side of the transport.
--
-- Figures of merit (2 cells, to t = 20, 18 steps, Omega_c dt / (h W) near 175 for the electrons):
-- the electrons stay at the drift, S and tau changing by less than 2e-15 of their values. The
-- positrons gyrate about it and keep tau - v_E S_x, which the force q (E + v x B) does not change,
-- to 1.2e-12. D does not change. This Lua run matches the C twin
-- (moments/creg/rt_sr_5m_exb_drift.c) bit for bit.

local Moments = G0.Moments
local SrEuler = G0.Moments.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass = 1.0 -- Mass of the electrons and of the positrons.
charge_elc = -1.0 -- Electron charge.
charge_pos = 1.0 -- Positron charge.
n0 = 1.0 -- Rest-frame number density of each species.
T0 = 1.0 -- Temperature (units of the rest-mass energy).
B0 = 800.0 -- Magnetic field (along z).
v_drift = 0.5 -- E x B drift velocity (along x, units of c).

-- Derived physical quantities (using normalized code units, c = 1).
E_perp = v_drift * B0 -- Electric field (along y).
W_drift = 1.0 / math.sqrt(1.0 - v_drift * v_drift) -- Lorentz factor of the drift.

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 2.0 -- Domain size (x-direction).
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (RC equation of state, HLLC fluxes), at the E x B drift.
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }
-- Positrons (RC equation of state, HLLC fluxes), at rest.
pos_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  -- Electrons, at the E x B drift.
  elc = Moments.Species.new {
    charge = charge_elc, mass = mass,
    equation = elc_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Conserved state [D, S_x, S_y, S_z, tau] of the spatial four-velocity (W_drift v_drift, 0, 0).
      return SrEuler.consVars(elc_euler, n0 * mass, T0 / mass, W_drift * v_drift, 0.0, 0.0)
    end,
  },

  -- Positrons, at rest.
  pos = Moments.Species.new {
    charge = charge_pos, mass = mass,
    equation = pos_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Conserved state [D, S_x, S_y, S_z, tau] of the gas at rest.
      return SrEuler.consVars(pos_euler, n0 * mass, T0 / mass, 0.0, 0.0, 0.0)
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
      return 0.0, E_perp, 0.0, 0.0, 0.0, B0
    end,

    evolve = false, -- Evolve field?
  }
}

-- Run application.
momentApp:run()
