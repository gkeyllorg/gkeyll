-- Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1, in three dimensions,
-- for general relativistic ideal MHD of an ideal gas, gas_gamma = 5/3, with a monopole field along
-- the flow, with the DG solver (3x, serendipity p1, 32^3 cells, positivity limiter, geometric
-- source inside each stage), the Lax flux with the largest speed in the curved coordinates and GLM
-- cleaning (c_h set each step, no damping). The gas is that of
-- rt_dg_gr_euler_coord_ks_michel_excision_3x: the sonic point is at r = 20 with rest-mass density
-- 1, outside of the box. The field is that of flow_field k = -0.5, sqrt(gamma) B^i = k sqrt(-g) rho
-- u^i, a monopole that exerts no force, so that the state is an exact stationary solution with psi
-- = 0: the Michel state of gkyl_gr_stationary (GKYL_GR_STATIONARY_MICHEL). The hole is at the
-- centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates, and the edges of the box hold
-- the exact state (fixed function); to t = 10. The cells whose centre lies inside of r = 1.2
-- (excision_radius), well inside of the horizon r = 2, are excised (spacetime.use_excision): they
-- stay empty, and their surface is a copy boundary (bc_excision). The surface is a staircase, and
-- through a face a wave at the speed of light (the GLM potential, the fast waves) can come back
-- from the copy unless 2 M n_r^2 > r, n_r the cosine between the normal of the face and the radius,
-- which no face at the horizon satisfies. The gas alone, supersonic, leaves there. The copy
-- boundary of MHD therefore belongs inside of the horizon, where its error stays: with the surface
-- at the horizon the differences below are 2.9e-3, 3.0e-2, 1.6e-3 and 2.9e-3 (HLLD flux). The state
-- is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down and field index
-- up. Variant of rt_dg_gr_mhd_coord_ks_michel_excision_tetrad_3x with the other Riemann solver.
-- Figures of merit (310 steps): the 208 excised cells are zero at the end; at t = 10 the L1
-- difference between the cell averages and those of the start, the exact state, over the L1 norm of
-- the latter, is 1.1e-3 (sqrt(gamma) D), 7.5e-3 (the three components of sqrt(gamma) S), 1.2e-3
-- (sqrt(gamma) tau) and 6.3e-4 (the three components of sqrt(gamma) B) over the cells with r > 2.5,
-- and 4.9e-3, 1.2e-1, 2.3e-2 and 4.3e-3 over all of the live cells, those inside of the horizon
-- included.

local Vlasov = G0.Vlasov
local GRMHD = G0.Vlasov.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.0 -- Black-hole spin parameter a = J / M.
r_excision = 1.2 -- Kerr-Schild radius of the excision region (inside the horizon).
r_sonic = 20.0 -- Sonic radius.
rho_sonic = 1.0 -- Rest-mass density at the sonic radius.
flow_field = -0.5 -- Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.
x_up = 5.0 -- Half width of the box.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Nz = 32 -- Cell count (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM cleaning (c_h set each step, no damping).
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "lax",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0
}

vlasovApp = Vlasov.App.new {
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up, -x_up },
  upper = { x_up, x_up, x_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,
  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates, excised inside its horizon.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh, excisionRadius = r_excision },
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_mhd = Vlasov.FluidSpecies.new {
    equation = gr_mhd,
    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Michel,
      sonicRadius = r_sonic,
      refDensity = rho_sonic,
      flowField = flow_field,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- The edges hold the exact state (z-direction).
    bcExcision = G0.SpeciesBc.bcCopy, -- Boundary condition of the surface of the excised cells.
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
