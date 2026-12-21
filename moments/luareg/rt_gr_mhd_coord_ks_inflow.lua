-- Stationary magnetized supersonic inflow through the horizon for general relativistic ideal MHD of
-- an ideal gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the finite-volume solver
-- (1x, geometric source in two half steps around the hyperbolic update), the Lax flux with the
-- largest speed in the curved coordinates and GLM cleaning (c_h set each step, no damping), on the
-- slab through the x axis of a Schwarzschild hole of mass M = 1 in Cartesian Kerr-Schild
-- coordinates (the metric of the axis, independent of y and z: with H = M/x,
-- alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H), gamma_xx = 1 + 2H, sqrt(-g) = 1). Stationary flow
-- conserves rho u^x = -Mdot and h u_t = -B, with u_t^2 = 1 - 2M/x + (u^x)^2. Upstream state at
-- x = 10: rho = 1, p = 0.05, u^x = -0.4. It is the slab inflow state of gkyl_gr_stationary
-- (GKYL_GR_STATIONARY_SLAB_INFLOW), with the field along the flow of flow_field k = -0.5:
-- sqrt(gamma) B^x = k sqrt(-g) rho u^x = k (-Mdot) = 0.2, uniform. Without divergence, current or
-- electric field in the frame of the gas, it exerts no force, and the state is an exact stationary
-- solution of GR MHD with psi = 0. Upstream, the Alfven speed along the field (0.185) is below the
-- sound speed (0.272), and both are below the flow speed relative to the static observers (0.408):
-- every characteristic enters at x = 10 and leaves at x = 1. The flow crosses the horizon x = 2;
-- domain [1, 10], 64 cells, held at the inflow edge (fixed function), copy at x = 1, to t = 20; the
-- correction potential of GLM is driven by the variation of the lapse along the field (the source
-- of gkyl_gr_mhd_source). The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi],
-- momentum index down, field index up. Variant of rt_gr_mhd_coord_ks_inflow_tetrad with the other
-- Riemann solver; GR MHD twin of rt_gr_euler_coord_ks_inflow. Figures of merit (64 cells, 141
-- steps, to t = 20): the cell averages of D differ from the exact ones by 2.99e-3 in L1, relative
-- to the L1 norm of the exact D; by the same measure S_x 1.44e-3 and tau 4.5e-4
-- (rt_gr_euler_coord_ks_inflow: 2.96e-3, 1.32e-3 and 2.40e-4 in 134 steps); sqrt(gamma) B^x differs
-- from the exact one by 6.2e-3 relative to its own L1 norm, |sqrt(gamma) psi| stays below 5.4e-3,
-- and S_y, S_z, B^y and B^z stay 0. Lua twin of creg/rt_gr_mhd_coord_ks_inflow.c.

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 1.0 -- Lower edge (inside the horizon).
x_up = 10.0 -- Upper edge (inflow).
rho_up = 1.0 -- Rest-mass density at the upper edge.
p_up = 0.05 -- Pressure at the upper edge.
ux_up = -0.4 -- Four-velocity u^x at the upper edge.
flow_field = -0.5 -- Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM cleaning (c_h set each step, no damping).
-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "lax",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0
}

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { x_lo },
  upper = { x_up },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, posX = 0.0, posY = 0.0, posZ = 0.0 },
  },

  -- Fluid.
  gr_mhd = Moments.Species.new {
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

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },
}

-- Run application.
momentApp:run()
