-- Schwarzschild black hole on a mapped grid for the first-order Bona-Masso vacuum Einstein
-- equations: mass M = 1 from the data of the stationary 1+log slice in isotropic coordinates (the
-- trumpet; extrinsic curvature in York's sign), with 1+log slicing and the integrated Gamma-driver
-- (c = 0.375, the square of the ratio of the shift speed to the gauge speed, and eta = 0.25) from
-- the shift of the slice; Roe flux, each wave limited (monotonized centered). The grid is a pencil
-- about the x axis: computational coordinates (s, u, v) with (x, y, z) = e^s (1, u, v) / sqrt(1 +
-- u^2 + v^2), 128 cells in s from ln(0.25) to ln(200), so that the isotropic radius r = e^s runs
-- from 0.25, inside the horizon (r = 0.83), to 200, and 3 cells in u and in v on [-1.5 ds, 1.5
-- ds], ds the cell size in s. The edges of u and v are planes through the origin, mirror edges of
-- the topology with reflecting conditions (the mirror image of the state); the inner edge is an
-- outflow edge (the characteristic fields that leave are extrapolated and none enters) and the
-- outer edge is radiative. The tensors of the state are in the Cartesian basis of (x, y, z):
-- [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i]. To t = 100. Figures of merit (128 cells
-- in s, 2307 steps; 64 cells, 1176 steps, and 256 cells, 4442 steps, in parentheses: -x, the cell
-- size in u and v follows that in s): under the driver the solution moves from the data of the
-- slice. At t = 100 the shift, at most 0.16 at t = 0, has changed by up to 1.7e-2 (1.5e-2,
-- 1.7e-2), the lapse of the innermost cell on the axis has gone from 0.1385 to 0.1522 (0.1420 to
-- 0.1621, 0.1367 to 0.1491), and the RMS change of the metric over the cells with r < 0.6 is 0.12
-- of the RMS of the metric (0.12, 0.12). With d_s = x^k d_k along a radial line of cells, by
-- centred differences of the cell averages, the RMS of x^k D_kij - d_s gamma_ij / 2 relative to
-- the RMS of x^k D_kij at t = 100 is 5.1e-3 over r < 0.6, 2.2e-3 over 0.6 <= r < 2.5 and 2.3e-3
-- over 2.5 <= r < 20 (2.0e-2, 9.7e-3 and 1.3e-2; 1.5e-3, 9.0e-4 and 6.2e-4), and that of x^k A_k -
-- d_s ln(alpha) relative to the RMS of x^k A_k is 1.5e-2, 5.3e-3 and 1.4e-3 (5.5e-2, 2.2e-2 and
-- 6.6e-3; 4.0e-3, 1.5e-3 and 4.0e-4). Lua twin of
-- creg/rt_vacuum_einstein_coord_trumpet_gamma_driver_schwarzschild_pencil_3x.c.

local Moments = G0.Moments

-- Spacetime parameters (using geometric units).
mass = 1.0 -- Mass of the black hole.
excision_radius = 1.0e-3 -- Isotropic radius of the excision region of the initial data.

-- Evolution parameters.
excision_threshold = 0.0 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.OnePlusLog -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Einstein -- Spacetime evolution system.
shift_condition = G0.SpacetimeShiftCondition.GammaDriver -- Spacetime shift condition.
shift_driver_c = 0.375 -- Square of the ratio of the shift speed to the gauge speed.
shift_driver_eta = 0.25 -- Damping rate of the Gamma-driver.

-- Simulation parameters.
Ns = 128 -- Cell count (radial direction).
Nu = 3 -- Cell count (first angular direction).
Nv = 3 -- Cell count (second angular direction).
rad_inner = 0.25 -- Isotropic radius of the inner edge.
rad_outer = 200.0 -- Isotropic radius of the outer edge.
cfl_frac = 0.4 -- CFL coefficient.

-- Derived simulation parameters.
ds = math.log(rad_outer / rad_inner) / Ns -- Cell size in s (the cells have the same size in u and v).

t_end = 100.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Metric of the spacetime.
local metric = Moments.Spacetime.BlackHole.new { mass = mass, coordinates = "trumpet", excisionRadius = excision_radius }

momentApp = Moments.App.new {
  
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { math.log(rad_inner), -0.5 * Nu * ds, -0.5 * Nv * ds },
  upper = { math.log(rad_outer), 0.5 * Nu * ds, 0.5 * Nv * ds },
  cells = { Ns, Nu, Nv },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    -- Gnomonic map: physical coordinates (x, y, z) from computational coordinates (s, u, v).
    mapc2p = function (t, zc)
      local s, u, v = zc[1], zc[2], zc[3]
      local rad_x = math.exp(s) / math.sqrt(1.0 + (u * u) + (v * v))

      return rad_x, rad_x * u, rad_x * v
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- s-direction.
      { lower = G0.Topology.Mirror, upper = G0.Topology.Mirror }, -- u-direction.
      { lower = G0.Topology.Mirror, upper = G0.Topology.Mirror }, -- v-direction.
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
    rpType = "roe",

    metric = metric, -- Initial data: the state of the equation object of the metric.

    bcx = { lower = { type = G0.SpeciesBc.bcOutflow }, upper = { type = G0.SpeciesBc.bcRadiative } }, -- Outflow and radiative boundary conditions (s-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcWall } }, -- Mirror boundary conditions (u-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcWall } } -- Mirror boundary conditions (v-direction).
  }
}

-- Run application.
momentApp:run()
