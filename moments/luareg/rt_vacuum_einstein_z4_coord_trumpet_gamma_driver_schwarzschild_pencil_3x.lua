-- Schwarzschild black hole on a mapped grid for the Z4 form of the first-order vacuum Einstein
-- equations, with its constraints damped: mass M = 1 from the data of the stationary 1+log slice in
-- isotropic coordinates (the trumpet; extrinsic curvature in York's sign), with 1+log slicing and
-- the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to the gauge
-- speed, and eta = 0.25) from the shift of the slice; Roe flux, each wave limited (monotonized
-- centered). Theta and Z_i are damped with kappa_1 / alpha in place of kappa_1 (kappa_1 = 0.5,
-- kappa_2 = 0), and D_kij - d_k gamma_ij / 2 at the rate alpha (kappa_D = 1). The grid is a pencil
-- about the x axis: computational coordinates (s, u, v) with (x, y, z) = e^s (1, u, v) / sqrt(1 +
-- u^2 + v^2), 64 cells in s from ln(0.25) to ln(200), so that the isotropic radius r = e^s runs
-- from 0.25, inside the horizon (r = 0.83), to 200, 12 cells in u and 8 in v, of the size ds of
-- those in s, so that abs(u) < 0.63 and abs(v) < 0.42. The edges of u and v are planes through the
-- origin, mirror edges of the topology with reflecting conditions (the mirror image of the state);
-- the inner edge is an outflow edge (the characteristic fields that leave are extrapolated and none
-- enters) and the outer edge is radiative. The tensors of the state are in the Cartesian basis of
-- (x, y, z): [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i, Theta]. To t = 40. Figures of
-- merit at t = 40 for 0.25 <= r < 0.6, 0.6 <= r < 2.5 and 2.5 <= r < 20 (470 steps; 128 x 24 x 16
-- cells, -x 128 -y 24 -z 16, 856 steps, in parentheses). With d_s = x^k d_k along a radial line of
-- cells, by centred differences of the cell averages: the RMS of x^k D_kij - d_s gamma_ij / 2
-- relative to the RMS of x^k D_kij is 1.8e-2, 9.3e-3 and 2.7e-3 (6.9e-3, 2.9e-3 and 7.6e-4), and
-- that of x^k A_k - d_s ln(alpha) relative to the RMS of x^k A_k is 6.3e-2, 2.3e-2 and 1.1e-2
-- (1.9e-2, 6.8e-3 and 3.7e-3). The largest abs(Theta) is 2.1e-2, 7.6e-3 and 1.7e-3 (2.0e-2, 2.5e-3
-- and 4.7e-4). The mass (R / 2) (1 + (R K_t)^2 - (d_s R)^2 / (r^2 gamma_rr)), 1 for the exact
-- solution, with gamma_rr the radial component of the metric, R = r sqrt(gamma_t), gamma_t and the
-- numerator of K_t = K_tt / gamma_t the means of the two diagonal components normal to the radius,
-- lies between 0.934 and 0.992, 0.955 and 0.979, and 0.893 and 0.951 (0.970 and 1.019, 0.986 and
-- 0.996, and 0.972 and 0.987). The exact solution is spherical: the largest difference of the lapse
-- over the cells of one s, relative to their mean, is 1.8e-2, 7.7e-3 and 4.2e-3 (1.1e-2, 3.0e-3 and
-- 9.2e-4). Lua twin of
-- creg/rt_vacuum_einstein_z4_coord_trumpet_gamma_driver_schwarzschild_pencil_3x.c.

local Moments = G0.Moments

-- Spacetime parameters (using geometric units).
mass = 1.0 -- Mass of the black hole.
excision_radius = 1.0e-3 -- Isotropic radius of the excision region of the initial data.

-- Evolution parameters.
excision_threshold = 0.0 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.OnePlusLog -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Z4 -- Spacetime evolution system.
shift_condition = G0.SpacetimeShiftCondition.GammaDriver -- Spacetime shift condition.
shift_driver_c = 0.375 -- Square of the ratio of the shift speed to the gauge speed.
shift_driver_eta = 0.25 -- Damping rate of the Gamma-driver.
z4_kappa1 = 0.5 -- Damping rate of the Z4 fields.
z4_kappa1_over_lapse = true -- Is z4_kappa1 divided by the lapse?
z4_kappa_d = 1.0 -- Damping rate of the constraint of the derivatives of the metric.

-- Simulation parameters.
Ns = 64 -- Cell count (radial direction).
Nu = 12 -- Cell count (first angular direction).
Nv = 8 -- Cell count (second angular direction).
rad_inner = 0.25 -- Isotropic radius of the inner edge.
rad_outer = 200.0 -- Isotropic radius of the outer edge.
cfl_frac = 0.4 -- CFL coefficient.

-- Derived simulation parameters.
ds = math.log(rad_outer / rad_inner) / Ns -- Cell size in s (the cells have the same size in u and v).

t_end = 40.0 -- Final simulation time.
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
    z4Kappa1 = z4_kappa1,
    z4Kappa1OverLapse = z4_kappa1_over_lapse,
    z4KappaD = z4_kappa_d,
    rpType = "roe",

    metric = metric, -- Initial data: the state of the equation object of the metric.

    bcx = { lower = { type = G0.SpeciesBc.bcOutflow }, upper = { type = G0.SpeciesBc.bcRadiative } }, -- Outflow and radiative boundary conditions (s-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcWall } }, -- Mirror boundary conditions (u-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcWall }, upper = { type = G0.SpeciesBc.bcWall } } -- Mirror boundary conditions (v-direction).
  }
}

-- Run application.
momentApp:run()
