-- E x B drift of two DG special relativistic Euler fluids in external fields at time steps much
-- longer than the cyclotron period (1x, uniform; c = 1). The fields are external and static: B =
-- 800 along z and E = 400 along y, so that the drift velocity is v_E = E / B = 0.5 along x.
-- Electrons and positrons are a Synge gas with three velocity dimensions, rest-frame density 1 and
-- temperature Theta = 1 (units of the rest-mass energy, specific enthalpy h = 4.3704); the
-- electrons start at the drift (Lorentz factor W = 1.155) and the positrons at rest. The
-- fluid-field coupling is the implicit source step of the staggered operator split, a time-centred
-- node solve.
--
-- Figures of merit (2 cells, to t = 20, 54 steps): the electrons stay at the drift at Omega_c dt /
-- (h W) = 56 to 64, S and tau changing by less than 2e-14 of their values. The positrons gyrate
-- about the drift and keep tau - v_E S_x, which the force q (E + v x B) does not change, to
-- round-off in the staggered state (the restart frames). A written frame and the integrated moments
-- hold the mean of the states before and after the source step of the output, about half a gyration
-- apart at these steps: the written positrons sit inside the gyration (S_x between 5.17 and 5.59
-- and tau between 6.19 and 6.42 after the first step, where the staggered states reach 0 to 10.8
-- and 4.7 to 10.1), with the kinetic energy of the oscillation between the two states left out of
-- tau, so that the written tau - v_E S_x is 3.60 to 3.62 against 4.74 at t = 0. D does not change
-- (below 5e-16).
local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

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
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (Synge gas, HLLC fluxes), at the E x B drift.
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Positrons (Synge gas, HLLC fluxes), at rest.
pos_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass,
    equation = elc_euler,

    init = function (t, xn)
      return SrEuler.consVars(elc_euler, n0 * mass, T0 / mass, W_drift * v_drift, 0.0, 0.0)
    end,
  },

  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass,
    equation = pos_euler,

    init = function (t, xn)
      return SrEuler.consVars(pos_euler, n0 * mass, T0 / mass, 0.0, 0.0, 0.0)
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    externalFieldInit = function (t, xn)
      -- Set external electric field and magnetic field.
      return 0.0, E_perp, 0.0, 0.0, 0.0, B0
    end,

    evolve = false, -- Evolve field?
  },
}

vlasovApp:run()
