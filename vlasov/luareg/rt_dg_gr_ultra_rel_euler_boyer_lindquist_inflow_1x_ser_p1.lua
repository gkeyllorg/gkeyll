-- Stationary supersonic inflow outside the horizon for the general relativistic Euler equations of
-- an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3, with the DG solver (1x,
-- polynomial order 1, positivity limiter, geometric source inside each stage) and the Lax flux with
-- the largest speed in the curved coordinates, on the slab through the x axis of a Schwarzschild
-- hole of mass M = 1 in the Cartesian-like form of Boyer-Lindquist coordinates with a = 0
-- (Schwarzschild coordinates; the metric of the axis, independent of y and z: alpha = sqrt(1 -
-- 2M/x), no shift, gamma_xx = 1/(1 - 2M/x), sqrt(-g) = 1). With n = e^(1/gas_gamma), stationary
-- flow conserves n u^x = -Ndot and n^(gas_gamma - 1) u_t = -B, with u_t^2 = 1 - 2M/x + (u^x)^2; the
-- state at x is the root n in (0, n_s) of (B/n^(gas_gamma - 1))^2 - Ndot^2/n^2 - (1 - 2M/x), n_s
-- the sonic value (bisection). Upstream state at x = 10: e = 1, u^x = -0.8. It is the slab inflow
-- state of gkyl_gr_stationary (GKYL_GR_STATIONARY_SLAB_INFLOW). The flow is supersonic everywhere;
-- domain [3, 10], outside of the horizon x = 2 where these coordinates end, 64 cells, held at the
-- inflow edge (fixed function), copy at x = 3 (every characteristic leaves there), to t = 20. The
-- state is sqrt(gamma) [E, S_x, S_y, S_z], momentum index down. Variant of
-- rt_dg_gr_ultra_rel_euler_boyer_lindquist_inflow_tetrad_1x with the other Riemann solver; DG twin
-- of moments/creg/rt_gr_ultra_rel_boyer_lindquist_inflow.c. Twin of
-- rt_dg_gr_ultra_rel_euler_kerr_schild_inflow_1x (Kerr-Schild coordinates, through the horizon).
-- Figures of merit (64 cells, polynomial order 1, to t = 20): the L1 differences of the cell
-- averages from the exact ones, over the L1 norm of the exact E, are 1.25e-5 for E, 1.29e-5 for
-- S_x. The finite-volume twin on the same 64 cells gives 2.69e-3 for E.

local Vlasov = G0.Vlasov
local GRUltraRelEuler = G0.Vlasov.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 3.0 -- Lower edge.
x_up = 10.0 -- Upper edge (inflow).
e_up = 1.0 -- Rest-frame energy density at the upper edge.
ux_up = -0.8 -- Four-velocity u^x at the upper edge.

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

-- Geometry: Schwarzschild in Boyer-Lindquist coordinates with a = 0.
spacetime = Vlasov.Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = 0.0, coordinates = "boyer-lindquist" } }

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
      state = G0.Stationary.SlabInflow,
      refPoint = { x_up },
      refDensity = e_up,
      refVelocity = ux_up,
    },
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
