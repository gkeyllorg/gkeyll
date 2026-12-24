-- Langmuir oscillation of a relativistically hot electron-positron plasma with two DG special
-- relativistic Euler fluids and the Maxwell field of the Vlasov app (1x). Both species are a Synge
-- gas with three velocity dimensions, rest-frame density 1 and temperature Theta = 1
-- (units of the rest-mass energy), and are at rest but for the velocities -/+ 10^-4 c cos(k x) of
-- the electrons and the positrons, k = 2 pi / 20; there is no field at t = 0. The current of the
-- counter-streaming species drives a standing Langmuir wave of frequency omega^2 = 2
-- omega_p^2 / h + c_s^2 k^2, with omega_p^2 = n q^2 / (epsilon_0 m) = 1 of one species, the
-- specific enthalpy h = K_3(1)/K_2(1) = 4.3704 of the gas in the inertia, and its sound speed
-- c_s = 0.5585: omega = 0.6989 (a cold plasma has omega = 1.414). The fluid-field coupling is the
-- staggered operator split with the implicit fluid-Maxwell source step; its node solve keeps the
-- entropy of each relativistic species and exchanges energy with the field exactly.
--
-- Figures of merit at t = 50 (32 cells, serendipity p1, 240 steps, omega dt = 0.146): the frequency
-- from the upward crossings of the mid level of the E_x field energy is 0.6977, against 0.6976 =
-- (2/dt) atan(omega dt/2) of the time-centred source step. The energy of the staggered state, the
-- field energy and the fluid energies tau (x-op_split_energy.gkyl, column 0), less the work of the
-- kicks (column 3, which the isentropic kicks take to 1.5e-13 of the total; the step does not
-- change), changes by less than 6e-14 of its value (round-off); the written field and fluid
-- energies, those of the time-centred state, are lower by the oscillation energy of column 1, at
-- most 2.3e-11 of the total (the largest field energy of the wave is 4.1e-7). The totals of D
-- change by less than 5e-14.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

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
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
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

  -- Electrons.
  elc = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(-1.0, xn)
    end
  },

  -- Positrons.
  pos = Vlasov.FluidSpecies.new {
    charge = charge_pos, mass = mass,
    equation = sr_euler,

    init = function (t, xn)
      return species_init(1.0, xn)
    end
  },

  -- Field.
  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end
  },
}

vlasovApp:run()
