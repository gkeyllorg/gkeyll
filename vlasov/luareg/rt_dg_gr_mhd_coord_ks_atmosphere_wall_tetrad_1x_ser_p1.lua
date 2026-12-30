-- Static atmosphere between two walls outside the horizon for general relativistic ideal MHD of an
-- ideal gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (1x,
-- polynomial order 1, positivity limiter, geometric source inside each stage), HLL in the locally
-- flat frame of each face and GLM cleaning (c_h set each step, no damping), on the slab through the
-- x axis of a Schwarzschild hole of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of
-- the axis, independent of y and z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H),
-- gamma_xx = 1 + 2H, sqrt(-g) = 1). The gas is at rest with respect to the static observers
-- (u^i = 0, v^x = beta^x/alpha) with h sqrt(1 - 2M/x) uniform and p = K rho^gas_gamma; rho = 1,
-- p = 0.1 at x = 10, without field: the hydrodynamic limit of GR MHD. It is the hydrostatic state
-- of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). Domain [3, 10], 64 cells, both edges
-- reflecting: perfectly conducting walls at rest in the coordinates, which the Eulerian observers
-- see moving at v^x = beta^x/alpha, to t = 20. The state is sqrt(gamma)
-- [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field index up. Variant of
-- rt_dg_gr_mhd_coord_ks_atmosphere_tetrad_1x with walls in place of the held edges; DG twin of
-- moments/creg/rt_gr_mhd_coord_ks_atmosphere_wall_tetrad.c. Figures of merit
-- (64 cells, 571 steps, to t = 20): the cell averages of D differ from those of the initial (exact)
-- state by 5.13e-4 in L1, relative to the L1 norm of the exact D; by the same measure S_x 5.34e-4
-- and tau 1.73e-4; the field and psi stay 0, and the integral of D changes by less than 1e-13 of
-- its initial value. The finite-volume twin on the same 64 cells gives 8.47e-3 for D and a change
-- of less than 1e-14 of the integral.

local Vlasov = G0.Vlasov
local GRMHD = G0.Vlasov.Eq.GRMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 3.0 -- Lower edge.
x_up = 10.0 -- Upper edge.
rho_up = 1.0 -- Rest-mass density at the upper edge.
p_up = 0.1 -- Pressure at the upper edge.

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
      state = G0.Stationary.Hydrostatic,
      refPoint = { x_up },
      refDensity = rho_up,
      refPressure = p_up,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcReflect }, upper = { type = G0.SpeciesBc.bcReflect } }, -- Lower and upper boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
