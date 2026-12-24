-- Two-stream instability of cold relativistic electron beams with DG special relativistic Euler
-- fluids and the Maxwell field of the Vlasov app (1x; c = 1). Two electron beams (RC equation of
-- state, Theta = 1e-4) of velocities +/- 0.9 c along x (Lorentz factor W = 2.294), each with half
-- of the density n0 = 1 in the laboratory frame. The ions are a neutralizing background that does
-- not move: they are not a species of the run, as in rt_vlasov_sr_twostream_1x1v, and the Maxwell
-- field advances E from the current of the beams. The electrostatic modes of cold beams obey 1 =
-- omega_b^2 [1 / (omega - k v)^2 + 1 / (omega + k v)^2], with omega_b^2 = n0 q^2 / (2 epsilon_0 m
-- W^3) the plasma frequency of a beam with its longitudinal mass W^3 m: they grow for k v < sqrt(2)
-- omega_b, fastest at k v = (sqrt(3) / 2) omega_b, the mode of the domain, at the rate omega_b / 2
-- = 0.10175. The velocities of both beams are perturbed by 1e-6 c cos(k x), and there is no field
-- at t = 0. The fluid-field coupling is the staggered operator split with the implicit
-- fluid-Maxwell source step.
--
-- Figures of merit (64 cells, to t = 90, 539 steps): the amplitude of E_x grows at the rate
-- 0.10167, half of the slope of the logarithm of the E_x field energy (epsilon_0 / 2) int E_x^2 dx
-- over 60 <= t <= 90, where that energy rises from 6.2e-7 to 2.7e-4 (the energy tau of the beams is
-- 41.5). The energy of the staggered state, the field energy and the fluid energies tau
-- (x-op_split_energy.gkyl, column 0), less the change at the step changes (column 3, 8.2e-9 of the
-- total, at the shortened last step), changes by less than 2e-13 of its value (round-off); the
-- written field and fluid energies, those of the time-centred state, are lower by the oscillation
-- energy of column 1, at most 1.9e-8 of the total. The totals of D change by less than 1e-13.
local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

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
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 90.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 900 -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron beam along +x (RC equation of state, HLLC fluxes).
elc_r_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Electron beam along -x (RC equation of state, HLLC fluxes).
elc_l_euler = SrEuler.new { eos = G0.SrEulerEOS.RC, gasGamma = 5.0 / 3.0, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  elc_r = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_r_euler,

    init = function (t, xn)
      local x = xn[1]

      -- Beam velocity with the perturbation that seeds the instability.
      local vx = v_beam + eps_amp * math.cos(k * x)
      local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.
      -- Uniform laboratory-frame density n0 / 2.
      return SrEuler.consVars(elc_r_euler, 0.5 * n0 * mass_elc / W, T0 / mass_elc, W * vx, 0.0, 0.0)
    end,
  },

  elc_l = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_l_euler,

    init = function (t, xn)
      local x = xn[1]

      -- Beam velocity with the perturbation that seeds the instability.
      local vx = -v_beam + eps_amp * math.cos(k * x)
      local W = 1.0 / math.sqrt(1.0 - vx * vx) -- Lorentz factor.
      -- Uniform laboratory-frame density n0 / 2.
      return SrEuler.consVars(elc_l_euler, 0.5 * n0 * mass_elc / W, T0 / mass_elc, W * vx, 0.0, 0.0)
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,
  },
}

vlasovApp:run()
