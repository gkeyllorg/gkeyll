-- Uniform gas under a time-dependent applied acceleration with the DG SR Euler solver on a mapped
-- grid (2x): rt_dg_sr_euler_app_accel_1x on the non-orthogonal map of
-- rt_dg_euler_wavy_free_stream_2x, x = u + a sin(2 pi u) sin(2 pi v),
-- y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions; the special
-- relativistic counterpart of rt_dg_euler_wavy_app_accel_2x. A gas at rest with rest-frame density
-- 1 and pressure 1 (ideal gas, gas_gamma = 1.4) is accelerated by a = a0 cos(omega t) (0.8, 0.6, 0)
-- with a0 = 16 and omega = 2, a force per unit rest mass sampled at the nodes of the geometry in
-- Cartesian components; the evolved state is J [D, S_x, S_y, S_z, tau]. The exact state is that of
-- rt_dg_sr_euler_app_accel_1x along (0.8, 0.6, 0): at t = 3 pi/4, S = (-6.4, -4.8, 0), tau =
-- 7.425537 and the speed 0.920093.
--
-- Figures of merit (serendipity p1, 16 x 16 cells, 410 steps): at t = 3 pi/4 the cell averages of
-- the momentum differ from the exact one by 4.6e-11 and those of tau by 4.1e-7; over the integrated
-- moments of every step tau differs from the exact one by at most 1.8e-6; the coefficients of the
-- slopes stay below 3e-13 (uniform state) and D stays 1 to round-off.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Background mass density.
p0 = 1.0 -- Background pressure.
a0 = 16.0 -- Amplitude of the applied acceleration.
omega = 2.0 -- Frequency of the applied acceleration.
ex = 0.8 -- Direction of the applied acceleration (x-component).
ey = 0.6 -- Direction of the applied acceleration (y-component).

Nx = 16 -- Cell count (x-direction).
Ny = 16 -- Cell count (y-direction).
L = 1.0 -- Domain size (every direction).
map_amp = 0.05 -- Amplitude of the sinusoidal map.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.75 * math.pi -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations (ideal gas, HLLC fluxes).
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, vdim = 3, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { L, L },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Non-orthogonal sinusoidal map of the box onto itself.
    mapc2p = function (t, zc)
      local u, v = zc[1], zc[2]
      local k = 2.0 * pi / L
      local su = math.sin(k * u)

      return u + map_amp * su * math.sin(k * v), v - map_amp * su * math.sin(2.0 * k * v)
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      -- Uniform gas at rest.
      local rho = rho0
      local p = p0

      -- Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    -- Applied acceleration function.
    appliedAccel = function (t, xn)
      return a0 * math.cos(omega * t) * ex, a0 * math.cos(omega * t) * ey, 0.0
    end,
    evolveAppliedAccel = true,
  },

  skipField = true,
}

vlasovApp:run()
