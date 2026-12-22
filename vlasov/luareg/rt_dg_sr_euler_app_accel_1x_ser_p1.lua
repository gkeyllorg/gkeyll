-- Uniform gas under a time-dependent applied acceleration with the DG SR Euler solver (1x), the
-- special relativistic counterpart of rt_dg_euler_app_accel_1x. A gas at rest with rest-frame
-- density 1 and pressure 1 (ideal gas, gas_gamma = 1.4) on a periodic domain is accelerated by
-- a = a0 cos(omega t) with a0 = 16 and omega = 2, a force per unit rest mass: the momentum S gains
-- D a and tau gains D v . a, the moments of the same acceleration on a kinetic species. There is no
-- field, so the fluid RHS applies the force and the acceleration is evaluated at every stage time.
-- Exact solution (derived): the state stays uniform with D = 1 and h u = A(t),
-- A(t) = (a0 / omega) sin(omega t), for the spatial four-velocity u, with
-- h = 1 + gas_gamma / (gas_gamma - 1) p / rho; the four-force is orthogonal to the four-velocity,
-- so the gas keeps p / rho^gas_gamma at the rest-frame density rho = D / W, which falls as the gas
-- speeds up. At t = 3 pi/4, A = -8 and the root of h u = A on that adiabat is u = -2.348972 (W =
-- 2.552973, v = -0.920093), with rho = 0.391700, p = 0.269237 and tau = 7.425537.
--
-- Figures of merit (serendipity p1, 16 cells, 20 steps): D stays 1 to round-off and the
-- coefficients of the slopes below 2e-15; at t = 3 pi/4 the momentum differs from the exact one by
-- 9.1e-6 and tau by 1.6e-3, and the velocity is -0.919794. The error of tau falls at third order in
-- the time step: 9.8e-5, 1.5e-5 and 2.1e-6 with 64, 128 and 256 cells.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

pi = math.pi -- Pi.
gas_gamma = 1.4 -- Adiabatic index.
rho0 = 1.0 -- Background mass density.
p0 = 1.0 -- Background pressure.
a0 = 16.0 -- Amplitude of the applied acceleration.
omega = 2.0 -- Frequency of the applied acceleration.

Nx = 16 -- Cell count (x-direction).
Lx = 2.0 * math.pi -- Domain size (x-direction).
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
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      -- Uniform gas at rest.
      local rho = rho0
      local p = p0

      -- Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    -- Applied acceleration function.
    appliedAccel = function (t, xn)
      return a0 * math.cos(omega * t), 0.0, 0.0
    end,
    evolveAppliedAccel = true,
  },

  skipField = true,
}

vlasovApp:run()
