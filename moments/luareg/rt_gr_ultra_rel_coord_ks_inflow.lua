-- Stationary supersonic inflow through the horizon for the general relativistic Euler equations of
-- an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3, with the finite-volume solver
-- (1x, geometric source in two half steps around the hyperbolic update) and the Lax flux with the
-- largest speed in the curved coordinates, on the slab through the x axis of a Schwarzschild hole
-- of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of the axis, independent of y and
-- z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H), gamma_xx = 1 + 2H, sqrt(-g) = 1).
-- With n = e^(1/gas_gamma), stationary flow conserves n u^x = -Ndot and n^(gas_gamma - 1) u_t = -B,
-- with u_t^2 = 1 - 2M/x + (u^x)^2; the state at x is the root n in (0, n_s) of (B/n^(gas_gamma -
-- 1))^2 - Ndot^2/n^2 - (1 - 2M/x), n_s the sonic value (bisection). Upstream state at x = 10: e =
-- 1, u^x = -0.8. It is the slab inflow state of gkyl_gr_stationary
-- (GKYL_GR_STATIONARY_SLAB_INFLOW). The flow is supersonic everywhere and crosses the horizon x =
-- 2; domain [1, 10], 64 cells, held at the inflow edge (fixed function), copy at x = 1 (every
-- characteristic leaves there), to t = 20. The state is sqrt(gamma) [E, S_x, S_y, S_z], momentum
-- index down. Variant of rt_gr_ultra_rel_kerr_schild_inflow_tetrad with the other Riemann solver;
-- Finite-volume twin of vlasov/creg/rt_dg_gr_ultra_rel_euler_kerr_schild_inflow_1x.c. Figures of
-- merit (64 cells, to t = 20): the cell averages of E differ from the exact ones by 1.78e-3 in L1,
-- relative to the L1 norm of the exact E; by the same measure S_x 6.56e-4.

local Moments = G0.Moments
local GRUltraRelEuler = G0.Moments.Eq.GRUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
x_lo = 1.0 -- Lower edge (inside the horizon).
x_up = 10.0 -- Upper edge (inflow).
e_up = 1.0 -- Rest-frame energy density at the upper edge.
ux_up = -0.8 -- Four-velocity u^x at the upper edge.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
cfl_frac = 0.9 -- CFL coefficient.

t_end = 20.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
-- Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
gr_ultra_rel_euler = GRUltraRelEuler.new {
  gasGamma = gas_gamma,
  rpType = "lax"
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
  gr_ultra_rel_euler = Moments.Species.new {
    equation = gr_ultra_rel_euler,

    -- Initial conditions: a stationary state.
    stationary = {
      state = G0.Stationary.SlabInflow,
      refPoint = { x_up },
      refDensity = e_up,
      refVelocity = ux_up,
    },

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcFixedFunc } }, -- Lower and upper boundary conditions (x-direction).
  },
}

-- Run application.
momentApp:run()
