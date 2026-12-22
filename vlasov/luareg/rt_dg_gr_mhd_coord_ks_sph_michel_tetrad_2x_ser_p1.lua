-- Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1 for general
-- relativistic ideal MHD of an ideal gas, gas_gamma = 5/3, with a monopole field along the flow,
-- with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
-- stage), HLL in the locally flat frame of each face and GLM cleaning
-- (c_h set each step, no damping), in the spherical chart (r, theta) of Kerr-Schild coordinates
-- (alpha = (1 + 2M/r)^(-1/2), beta^r = 2M/(r + 2M), gamma_rr = 1 + 2M/r, sqrt(gamma) = r^2
-- sin(theta) sqrt(gamma_rr)). Stationary spherical flow conserves r^2 rho u^r = -Mdot and
-- h u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 and p = K rho^gas_gamma; the sonic point is at r = 20
-- with rest-mass density 1. It is the Michel state of gkyl_gr_stationary
-- (GKYL_GR_STATIONARY_MICHEL) with the field along the flow of flow_field k = -0.5: sqrt(gamma)
-- B^r = k sqrt(-g) rho u^r = k (-Mdot) sin(theta), a monopole without current that exerts no force,
-- so that the state is an exact stationary solution of GR MHD with psi = 0 (plasma beta 1.4 at
-- r = 10, 0.08 at the horizon). The grid is logarithmic in r on [1, 10] and, in theta on [0, pi],
-- finer at the equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges
-- theta = 0 and pi are the axis; the inner edge is inside the horizon (r = 2), where every
-- characteristic leaves (copy), and the outer edge holds the exact state (fixed function); to
-- t = 20. The state is sqrt(gamma) [D, S_r, S_theta, S_phi, tau, B^r, B^theta, B^phi, psi],
-- momentum index down and field index up in the basis of the chart. Variant of
-- rt_dg_gr_mhd_coord_ks_sph_michel_2x with the other Riemann solver; GR MHD twin of
-- rt_dg_gr_euler_coord_ks_sph_michel_tetrad_2x. Figures of merit (32 x 16 cells, 1253 steps, to
-- t = 20): the L1 difference between the cell averages and those of the initial (exact) state, over
-- the L1 norm of the latter (weights dr dtheta), is 9.9e-4 (sqrt(gamma) D), 5.7e-3 (sqrt(gamma)
-- S_r), 1.0e-3 (sqrt(gamma) tau) and 3.9e-4 (sqrt(gamma) B^r), the same to two digits over the
-- cells next to the axis alone; the error of S_r sits at the horizon, where the field dominates.
-- They fall by 4.0 and 4.3 (D) and by 5.3 and 5.0 (S_r) from 16 x 8 to 64 x 32 cells
-- (rt_dg_gr_euler_coord_ks_sph_michel_tetrad_2x: 5.8e-4, 9.1e-4 and 4.4e-4 for D, S_r and tau).
-- |sqrt(gamma) psi| stays below 2.5e-3 of sqrt(gamma) B^r; S_theta and B^theta stay below 5e-8 and
-- 2e-9 of S_r and B^r, and S_phi and B^phi stay 0.

local Vlasov = G0.Vlasov
local GRMHD = G0.Vlasov.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
pi = math.pi -- Pi.
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_lo = 1.0 -- Lower edge (inside the horizon).
r_up = 10.0 -- Upper edge (inflow).
r_sonic = 20.0 -- Sonic radius.
rho_sonic = 1.0 -- Rest-mass density at the sonic radius.
flow_field = -0.5 -- Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.

-- Simulation parameters.
Nr = 32 -- Cell count (r-direction).
Ntheta = 16 -- Cell count (theta-direction).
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

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { 1.0, 1.0 },
  cells = { Nr, Ntheta },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction.

  -- Geometry: the chart, the mapping of the grid and the kind of its edges.
  geometry = Vlasov.Geometry.new {
    chart = "spherical",

    -- Computational coordinates (xi, eta) in [0, 1]^2 to the coordinates of the chart: the radius
    -- r = r_lo (r_up/r_lo)^xi and the polar angle theta = pi (eta + sin(2 pi eta)/(4 pi)), finer at
    -- the equator than at the poles.
    mapc2pPos = {
      { pmap = function (t, xc) return r_lo * (r_up / r_lo) ^ xc[1] end },
      { pmap = function (t, xc) return pi * (xc[1] + 0.5 * math.sin(2.0 * pi * xc[1]) / (2.0 * pi)) end },
    },

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- r-direction.
      { lower = G0.Topology.Axis, upper = G0.Topology.Axis }, -- theta-direction.
    },
  },

  -- Spacetime: a black hole in Kerr-Schild coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0 },
  },

  -- Fluid.
  gr_mhd = Vlasov.FluidSpecies.new {
    equation = gr_mhd,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Michel,
      refDensity = rho_sonic,
      sonicRadius = r_sonic,
      flowField = flow_field,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (r-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
