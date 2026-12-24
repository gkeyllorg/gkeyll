-- Stationary magnetized supersonic inflow through the horizon for general relativistic ideal MHD of
-- an ideal gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (1x,
-- polynomial order 1, positivity limiter, geometric source inside each stage), HLL in the locally
-- flat frame of each face and GLM cleaning (c_h set each step, no damping), on the slab through the
-- x axis of a Schwarzschild hole of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of
-- the axis, independent of y and z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H),
-- gamma_xx = 1 + 2H, sqrt(-g) = 1). Stationary flow conserves rho u^x = -Mdot and h u_t = -B, with
-- u_t^2 = 1 - 2M/x + (u^x)^2. Upstream state at x = 10: rho = 1, p = 0.05, u^x = -0.4. It is the
-- slab inflow state of gkyl_gr_stationary (GKYL_GR_STATIONARY_SLAB_INFLOW), with the field along
-- the flow of flow_field k = -0.5: sqrt(gamma) B^x = k sqrt(-g) rho u^x = k (-Mdot) = 0.2, uniform,
-- an exact stationary solution of GR MHD with psi = 0. Every characteristic enters at x = 10 and
-- leaves at x = 1. The flow crosses the horizon x = 2; domain [1, 10], 64 cells, held at the inflow
-- edge (fixed function), copy at x = 1, to t = 20; the correction potential of GLM is driven by the
-- variation of the lapse along the field (the source of gkyl_gr_mhd_source). The state is
-- sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field index up.
-- Variant of rt_dg_gr_mhd_coord_ks_inflow_1x with the other Riemann solver; DG twin of
-- moments/creg/rt_gr_mhd_coord_ks_inflow_tetrad.c and GR MHD twin of
-- rt_dg_gr_euler_coord_ks_inflow_tetrad_1x. Figures of merit (64 cells, 419 steps, to t = 20): the
-- cell averages of D differ from those of the initial (exact) state by 2.96e-5 in L1, relative to
-- the L1 norm of the exact D; by the same measure S_x 8.99e-6 and tau 2.63e-6; sqrt(gamma) B^x
-- differs from the exact one by 7.4e-6 relative to its own L1 norm; |sqrt(gamma) psi| stays below
-- 2.2e-5, and S_y, S_z, B^y and B^z stay 0 (rt_dg_gr_euler_coord_ks_inflow_tetrad_1x: 2.97e-5 for
-- D). The error of D falls by 4.1, 4.1 and 4.0 from 32 to 256 cells. The finite-volume twin on the
-- same 64 cells gives 1.61e-3 for D and 6.2e-3 for B^x (141 steps), and 3.9e-4 for D on 256 cells.

local Vlasov = G0.Vlasov
local GRMHD = G0.Vlasov.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 1.0 -- Lower edge (inside the horizon).
x_up = 10.0 -- Upper edge (inflow).
rho_up = 1.0 -- Rest-mass density at the upper edge.
flow_field = -0.5 -- Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.
p_up = 0.05 -- Pressure at the upper edge.
ux_up = -0.4 -- Four-velocity u^x at the upper edge.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM cleaning (c_h set each step, no damping).
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "hll",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0
}

-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0 } }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  spacetime = spacetime,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  gr_mhd = Vlasov.FluidSpecies.new {
    equation = gr_mhd,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.SlabInflow,
      refPoint = { x_up },
      refDensity = rho_up,
      refPressure = p_up,
      refVelocity = ux_up,
      flowField = flow_field,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
