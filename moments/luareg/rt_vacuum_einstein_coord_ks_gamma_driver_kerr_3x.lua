-- Kerr black hole in three dimensions for the first-order Bona-Masso vacuum Einstein equations:
-- mass M = 0.5 and dimensionless spin -0.3 at the centre of the box [-5, 5]^3, from the data of the
-- stationary Cartesian Kerr-Schild slice (extrinsic curvature in York's sign), with 1+log slicing
-- and the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to the
-- gauge speed, so mu = 0.75 alpha, and eta = 1) from the Kerr-Schild shift; HLL flux, 48^3 cells,
-- radiative edges, to t = 50. The data are the zero state at the quadrature points (eight Gauss
-- points a cell) within the outer horizon, so the cells wholly within it hold the zero state
-- (excised), and a cell whose lapse is below 0.3 is frozen (excision_threshold): its faces carry no
-- waves and it takes no source. The state is [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i,
-- B_k^i].
-- Figures of merit (48 x 48 x 48 cells, 188 steps; 64 x 64 x 64 cells, 250 steps, in parentheses):
-- 432 (1064) cells are excised at t = 0, the only frozen ones, and 1064 (3184) are frozen at t =
-- 50. Over the cells farther than 1 from every frozen cell and than 1.5 from the faces, at t = 50,
-- the lapse lies in [0.843, 0.892] ([0.820, 0.886]), and the largest |D_kij - d_k gamma_ij / 2| and
-- |A_k - d_k ln(alpha)|, by centred differences of the cell averages, are 1.1e-2 and 4.6e-3 (1.6e-2
-- and 7.6e-3). Over the same cells the shift has moved from its Kerr-Schild value by up to 3.1e-1
-- (2.8e-1), and |beta^i| is at most 6.2e-3 (2.1e-2). Lua twin of
-- creg/rt_vacuum_einstein_coord_ks_gamma_driver_kerr_3x.c.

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
shift_condition = G0.SpacetimeShiftCondition.GammaDriver -- Spacetime shift condition.
shift_driver_c = 0.375 -- Square of the ratio of the shift speed to the gauge speed.
shift_driver_eta = 1.0 -- Damping rate of the Gamma-driver.

-- Simulation parameters.
Nx = 48 -- Cell count (x-direction).
Ny = 48 -- Cell count (y-direction).
Nz = 48 -- Cell count (z-direction).
Lx = 10.0 -- Domain size (x-direction).
Ly = 10.0 -- Domain size (y-direction).
Lz = 10.0 -- Domain size (z-direction).
cfl_frac = 0.8 -- CFL coefficient.

t_end = 50.0 -- Final simulation time.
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
    shiftCondition = shift_condition,
    shiftDriverC = shift_driver_c,
    shiftDriverEta = shift_driver_eta,

    metric = metric, -- Initial data: the state of the equation object of the metric.

    bcx = { lower = { type = G0.SpeciesBc.bcRadiative }, upper = { type = G0.SpeciesBc.bcRadiative } }, -- Radiative boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcRadiative }, upper = { type = G0.SpeciesBc.bcRadiative } }, -- Radiative boundary conditions (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcRadiative }, upper = { type = G0.SpeciesBc.bcRadiative } } -- Radiative boundary conditions (z-direction).
  }
}

-- Run application.
momentApp:run()
