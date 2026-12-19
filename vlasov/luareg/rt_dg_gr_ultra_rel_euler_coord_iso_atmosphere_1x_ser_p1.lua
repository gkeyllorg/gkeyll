-- Static atmosphere outside the horizon for the general relativistic Euler equations of an
-- ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3, with the DG solver (1x,
-- polynomial order 1, positivity limiter, geometric source inside each stage) and the Lax flux with
-- the largest speed in the curved coordinates, on the slab through the x axis of a Schwarzschild
-- hole of mass M = 1 in isotropic coordinates (the metric of the axis, independent of y and z: with
-- psi = 1 + M/(2x), alpha = (1 - M/(2x))/psi, no shift, gamma_ij = psi^4 delta_ij; the areal radius
-- is r = x psi^2). The gas is at rest with respect to the static observers (u^i = 0, v^x = 0) with
-- e^((gas_gamma - 1)/gas_gamma) sqrt(1 - 2M/r) uniform; e = 1 at r = 10. It is the hydrostatic
-- state of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). Domain from r = 3 to r = 10 (x from
-- 1.866 to 8.972), 64 cells, both edges held (fixed function), to t = 20. The state is sqrt(gamma)
-- [E, S_x, S_y, S_z], momentum index down. Variant of
-- rt_dg_gr_ultra_rel_euler_isotropic_atmosphere_tetrad_1x with the other Riemann solver; DG twin of
-- moments/creg/rt_gr_ultra_rel_isotropic_atmosphere.c. Twin of
-- rt_dg_gr_ultra_rel_euler_kerr_schild_atmosphere_1x (Kerr-Schild coordinates). Figures of merit
-- (64 cells, polynomial order 1, to t = 20): the L1 differences of the cell averages from the exact
-- ones, over the L1 norm of the exact E, are 4.82e-3 for E, 2.13e-3 for S_x (zero in the exact
-- state). The finite-volume twin on the same 64 cells gives 6.29e-2 for E.

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
r_lo = 3.0 -- Areal radius of the lower edge.
r_up = 10.0 -- Areal radius of the upper edge.
-- Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
x_lo = 0.5 * (r_lo - mass_bh + math.sqrt(r_lo * (r_lo - 2.0 * mass_bh))) -- Lower edge.
x_up = 0.5 * (r_up - mass_bh + math.sqrt(r_up * (r_up - 2.0 * mass_bh))) -- Upper edge.
e_up = 1.0 -- Rest-frame energy density at the upper edge.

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

-- Fluid equations.
gr_ultra_rel_euler = GRUltraRelEuler.new { gasGamma = gas_gamma, rpType = "lax" }

-- Geometry: Schwarzschild in isotropic coordinates.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, coordinates = "isotropic" } }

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
  gr_ultra_rel_euler = Vlasov.FluidSpecies.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.Hydrostatic,
      refPoint = { x_up },
      refDensity = e_up,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
