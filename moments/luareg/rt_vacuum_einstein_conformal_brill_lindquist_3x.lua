-- Two black holes in three dimensions for the conformal first-order Bona-Masso vacuum Einstein
-- equations: Brill-Lindquist data (time-symmetric and conformally flat, with the lapse of the
-- gkyl_gr_brill_lindquist object and zero shift) for masses 0.5 at (-2.5, 0, 0) and (2.5, 0, 0) in
-- the box [-5, 5]^3, with 1+log slicing and the shift held at zero; HLL flux, 48 x 48 x 48 cells,
-- copy edges, to t = 10. The data are the zero state at the quadrature points (eight Gauss points a
-- cell) within the horizon of either hole, the object's default excision radius alpha_i / (1 +
-- alpha_j / d) = 0.228 (alpha_i the coefficients of its conformal factor, d the separation), so the
-- cells wholly within one hold the zero state (excised), and a cell whose lapse is below 0.3 is
-- frozen (excision_threshold): its faces carry no waves and it takes no source. The state is
-- [gamma-tilde_ij, alpha, K_ij, D-tilde_kij, A_k, V-tilde_i, beta^i, B_k^i, W, d_i W, d_i d_j W],
-- with gamma-tilde = psi^-4 gamma, psi = det(gamma)^(1/12) and W = psi^-2 of the initial data,
-- which the equations hold fixed. Variant of rt_vacuum_einstein_brill_lindquist_3x for the
-- conformal system.
-- Figures of merit (48 x 48 x 48 cells, 36 steps; 64 x 64 x 64 cells, 48 steps, in parentheses): 0
-- (16) cells are excised, and 64 (176) are frozen at t = 0 and 64 (176) at t = 10. Over the cells
-- farther than 1 from every frozen cell and than 1.5 from the faces, at t = 10, the lapse lies in
-- [1.019, 1.116] ([1.042, 1.144]), and the largest |D-tilde_kij - d_k gamma-tilde_ij / 2| and |A_k
-- - d_k ln(alpha)|, by centred differences of the cell averages, are 1.2e-2 and 2.9e-2 (1.1e-2 and
-- 2.9e-2). Over the same cells the largest change of W, which the HLL flux diffuses, is 6.3e-2
-- (5.0e-2). rt_vacuum_einstein_brill_lindquist_3x gives [0.747, 0.886] ([0.740, 0.879]) for the
-- lapse. Lua twin of creg/rt_vacuum_einstein_conformal_brill_lindquist_3x.c.

local Moments = G0.Moments

-- Spacetime parameters (using geometric units).
mass1 = 0.5 -- Mass of the first black hole.
mass2 = 0.5 -- Mass of the second black hole.

pos_x1 = -2.5 -- Position of the first black hole (x-direction).
pos_y1 = 0.0 -- Position of the first black hole (y-direction).
pos_z1 = 0.0 -- Position of the first black hole (z-direction).

pos_x2 = 2.5 -- Position of the second black hole (x-direction).
pos_y2 = 0.0 -- Position of the second black hole (y-direction).
pos_z2 = 0.0 -- Position of the second black hole (z-direction).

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
local metric = Moments.Spacetime.BrillLindquist.new { mass1 = mass1, mass2 = mass2, posX1 = pos_x1, posY1 = pos_y1, posZ1 = pos_z1, posX2 = pos_x2, posY2 = pos_y2, posZ2 = pos_z2 }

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
