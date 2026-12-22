-- Langmuir oscillation of a relativistically hot electron-positron plasma: the input of
-- rt_dg_sr_5m_langmuir_1x_ser_p1.lua with the RC equation of state instead of the Synge gas with
-- three velocity dimensions. The frequency of the standing wave is
-- omega^2 = 2 omega_p^2 / h + c_s^2 k^2, with the specific enthalpy
-- h = 2 (6 Theta^2 + 4 Theta + 1) / (3 Theta + 2) = 4.4 and the sound speed
-- c_s = sqrt(Theta h' / (h (h' - 1))) = 0.5564 of the gas at Theta = 1: omega = 0.6965.
--
-- Figures of merit at t = 50 (32 cells, serendipity p1, 240 steps, omega dt = 0.145): the frequency
-- from the times of the maxima of the E_x field energy is 0.6954, against 0.6953 = (2 / dt)
-- atan(omega dt / 2) of the time-centred source step. The sum of the field energy and of the fluid
-- energies tau changes by less than 2e-13 of its value, and the totals of D by less than 5e-14
-- (round-off).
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

-- Electron/positron equations (Synge gas with three velocity dimensions, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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
