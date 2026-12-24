-- Advection in specified electromagnetic fields with a DG special relativistic Euler fluid of the
-- Vlasov app (1x, uniform; c = 1), the counterpart of rt_dg_5m_em_advect_1x_ser_p1.lua and of
-- rt_vlasov_sr_em_advect_1x3v_ser_p1.lua: an electron fluid (Synge gas with three velocity
-- dimensions, rest-frame density 1, Theta = 0.25) at rest in the external fields E_z = cos(omega t)
-- and B_0 = 1 along x, omega = 0.5 Omega_c with Omega_c = q B_0 / m the cyclotron frequency, the
-- non-resonant case. The fields are external (the field itself is static) and the fluid does not
-- feed back on them. The fluid-field coupling is the implicit source step of the staggered operator
-- split, the external field evaluated at the midpoint of each source interval.
--
-- The uniform fluid follows d(h u)/dt = (q / m) (E + u x B / W), with u the four-velocity, W =
-- sqrt(1 + |u|^2) and h = K_3(1/Theta)/K_2(1/Theta) the specific enthalpy on the isentrope of the
-- fluid, on which ln(Theta K_2(1/Theta)) + h/Theta - ln(D/W) is constant (its rest-frame density is
-- D / W; K_n the modified Bessel functions). Integrated with the classical Runge-Kutta scheme
-- (step 2e-4), S / D = h u has the y and z components (-2.573952, 4.013299) at t = 10 and the
-- largest magnitude 4.8388 at t = 9.425: the drive accelerates the fluid to relativistic speed,
-- which detunes the cyclotron frequency Omega_c / (h W).
--
-- Figures of merit (2 cells, 80 steps): at t = 10, S_y / D = -2.572471 and S_z / D = 4.009875,
-- errors 1.5e-3 and 3.4e-3 (3.6e-4 and 6.9e-4 at half the step: the written state, the mean of the
-- states before and after the source step of the output, is second order in the step); D does not
-- change and the state stays uniform.
local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Mathematical constants (dimensionless).
pi = math.pi -- Pi.

-- Physical constants (using normalized code units, c = 1).
epsilon0 = 1.0 -- Permittivity of free space.
mu0 = 1.0 -- Permeability of free space.
mass_elc = 1.0 -- Electron mass.
charge_elc = -1.0 -- Electron charge.
n0 = 1.0 -- Rest-frame number density.
T0 = 0.25 -- Temperature (units of the rest-mass energy).
B0 = 1.0 -- Magnetic field (along x).
omega = 0.5 -- Frequency of the electric field, in units of the cyclotron frequency.

-- Simulation parameters.
Nx = 2 -- Cell count (x-direction).
Lx = 4.0 * pi -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 1.0 / 64.0 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Electrons (Synge gas, HLLC fluxes).
elc_euler = SrEuler.new { eos = G0.SrEulerEOS.Synge, vdim = 3, rpType = G0.SrEulerRP.HLLC }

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
    charge = charge_elc, mass = mass_elc,
    equation = elc_euler,

    init = function (t, xn)
      return SrEuler.consVars(elc_euler, n0 * mass_elc, T0 / mass_elc, 0.0, 0.0, 0.0)
    end,
  },

  field = Vlasov.Field.new {
    epsilon0 = epsilon0, mu0 = mu0,

    init = function (t, xn)
      return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end,

    externalFieldInit = function (t, xn)
      -- Set external electric field and magnetic field.
      return 0.0, 0.0, math.cos(omega * t), B0, 0.0, 0.0
    end,

    evolve = false, -- Evolve field?
    evolveExternalField = true,
  },
}

vlasovApp:run()
