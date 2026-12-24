-- Filamentation (Weibel) instability of cold relativistic electron beams with DG special
-- relativistic Euler fluids and the Maxwell field of the Vlasov app (1x; c = 1). Two electron beams
-- (Synge gas with three velocity dimensions, Theta = 1e-4) of velocities +/- 0.9 c along
-- z (Lorentz factor W = 2.294), each with half of the density n0 = 1 in the laboratory frame. The
-- ions are a neutralizing background that does not move: they are not a species of the run, as in
-- rt_vlasov_sr_weibel_1x2v, and the Maxwell field advances E from the current of the beams. The
-- transverse mode (E_z, B_y) of cold beams with the wave vector k along x, across the beams, obeys
-- omega^4 - omega^2 (c^2 k^2 + omega_p^2 / W^3) - omega_p^2 k^2 v^2 / W = 0,
-- with omega_p^2 = n0 q^2 / (epsilon_0 m) = 1, and grows at Gamma with Gamma^2 = [sqrt(a^2 + 4
-- omega_p^2 k^2 v^2 / W) - a] / 2, a = c^2 k^2 + omega_p^2 / W^3: Gamma = 0.51230 for k = 1. The
-- field B_y = 1e-6 cos(k x) seeds it. The fluid-field coupling is the staggered operator split with
-- the implicit fluid-Maxwell source step.
--
-- Figures of merit (32 cells, to t = 25, 382 steps): the amplitude of B_y grows at the rate
-- 0.51208, half of the slope of the logarithm of the B_y field energy int B_y^2 dx / (2 mu_0) over
-- 15 <= t <= 25, where that energy rises from 9.0e-8 to 2.4e-3 (the energy tau of the beams is
-- 8.13). The sum of the field energy and of the fluid energies tau of the written state, the
-- time-centred state, changes by 3.0e-7 of its value, and the totals of D by less than 5e-14
-- (round-off).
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
B_seed = 1.0e-6 -- Amplitude of the magnetic field that seeds the instability.
k = 1.0 -- Wavenumber.

-- Derived physical quantities (using normalized code units, c = 1).
W_beam = 1.0 / math.sqrt(1.0 - v_beam * v_beam) -- Lorentz factor of the beams.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Lx = 2.0 * pi / k -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 -- CFL coefficient.

t_end = 25.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = 500 -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electron beam along +z (Synge gas, HLLC fluxes).
elc_u_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

-- Electron beam along -z (Synge gas, HLLC fluxes).
elc_d_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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

  elc_u = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_u_euler,

    init = function (t, xn)
      return SrEuler.consVars(elc_u_euler, 0.5 * n0 * mass_elc / W_beam, T0 / mass_elc, 0.0, 0.0, W_beam * v_beam)
    end,
  },

  elc_d = Vlasov.FluidSpecies.new {
    charge = charge_elc, mass = mass_elc,
    equation = elc_d_euler,

    init = function (t, xn)
      return SrEuler.consVars(elc_d_euler, 0.5 * n0 * mass_elc / W_beam, T0 / mass_elc, 0.0, 0.0, -W_beam * v_beam)
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      local x = xn[1]

      -- Set electric field, magnetic field and correction potentials.
      return 0.0, 0.0, 0.0, 0.0, B_seed * math.cos(k * x), 0.0, 0.0, 0.0
    end,
  },
}

vlasovApp:run()
