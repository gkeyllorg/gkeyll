-- Kerr black hole in three dimensions for the conformal first-order Bona-Masso vacuum Einstein
-- equations: mass M = 0.5 and dimensionless spin -0.3 at the centre of the box [-5, 5]^3, from the
-- data of the stationary Cartesian Kerr-Schild slice (extrinsic curvature in York's sign), with
-- 1+log slicing and the shift at its Kerr-Schild value (zero flux and zero source); HLL flux, 48^3
-- cells, copy edges, to t = 10. The data are the zero state at the quadrature points (eight Gauss
-- points a cell) within the outer horizon, so the cells wholly within it hold the zero state
-- (excised), and a cell whose lapse is below 0.3 is frozen (excision_threshold): its faces carry no
-- waves and it takes no source. The state is [gamma-tilde_ij, alpha, K_ij, D-tilde_kij, A_k,
-- V-tilde_i, beta^i, B_k^i, W, d_i W, d_i d_j W], with gamma-tilde = psi^-4 gamma, psi =
-- det(gamma)^(1/12) and W = psi^-2 of the initial data, which the equations hold fixed.
-- Plain-system counterpart, with radiative edges and the Gamma-driver, neither of which the
-- conformal system takes: rt_vacuum_einstein_coord_ks_gamma_driver_kerr_3x.
-- Figures of merit (48 x 48 x 48 cells, 40 steps; 64 x 64 x 64 cells, 54 steps, in parentheses):
-- 304 (856) cells are excised, and 408 (1000) are frozen at t = 0 and 496 (1372) at t = 10. Over
-- the cells farther than 1 from every frozen cell and than 1.5 from the faces, at t = 10, the lapse
-- lies in [0.573, 0.698] ([0.579, 0.717]), and the largest |D-tilde_kij - d_k gamma-tilde_ij / 2|
-- and |A_k - d_k ln(alpha)|, by centred differences of the cell averages, are 5.0e-2 and 1.6e-2
-- (5.2e-2 and 1.3e-2). Over the same cells the largest changes of the shift and of W, which the HLL
-- flux diffuses, are 1.1e-1 and 5.9e-3 (7.6e-2 and 4.8e-3), where |beta^i| reaches 0.33 (0.32). Lua
-- twin of creg/rt_vacuum_einstein_conformal_coord_ks_kerr_3x.c.

local Moments = G0.Moments

-- Spacetime parameters (using geometric units).
mass = 0.5 -- Mass of the black hole.
spin = -0.3 -- Spin of the black hole.

pos_x = 0.0 -- Position of the black hole (x-direction).
pos_y = 0.0 -- Position of the black hole (y-direction).
pos_z = 0.0 -- Position of the black hole (z-direction).

-- Evolution parameters.
excision_threshold = 0.3 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.OnePlusLog -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Einstein -- Spacetime evolution system.

-- Simulation parameters.
Nx = 48 -- Cell count (x-direction).
Ny = 48 -- Cell count (y-direction).
Nz = 48 -- Cell count (z-direction).
Lx = 10.0 -- Domain size (x-direction).
Ly = 10.0 -- Domain size (y-direction).
Lz = 10.0 -- Domain size (z-direction).
cfl_frac = 0.8 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Metric of the spacetime.
local metric = Moments.Spacetime.BlackHole.new { mass = mass, spin = spin, posX = pos_x, posY = pos_y, posZ = pos_z }

momentApp = Moments.App.new {
  
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx, -0.5 * Ly, -0.5 * Lz },
  upper = { 0.5 * Lx, 0.5 * Ly, 0.5 * Lz },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction (x-, y- and z-directions).
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Evolved spacetime.
  spacetime = Moments.Spacetime.new {
    evolve = true,
    excisionThreshold = excision_threshold,
    spacetimeSlicing = spacetime_slicing,
    spacetimeEvolution = spacetime_evolution,
    useConformal = true,

    metric = metric, -- Initial data: the state of the equation object of the metric.

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (z-direction).
  }
}

-- Run application.
momentApp:run()
