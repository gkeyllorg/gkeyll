-- Gauge pulse in flat space for the first-order Bona-Masso vacuum Einstein equations with 1+log
-- slicing, the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to
-- the gauge speed, so mu = 0.75 alpha, and eta = 1) and radiative edges: alpha = 1 + A exp(-r^2 /
-- w^2), A = 1e-3, w = 1, A_k = d_k ln(alpha), gamma_ij = delta_ij and the rest zero, on [-4, 4]^3.
-- The radiative edges set the ghost state by characteristic field in the frame of each face
-- (GKYL_SPECIES_RADIATIVE): the fields that leave the box extrapolate their departure from flat
-- space with its fall-off in the distance r from the origin, the fields that enter take the
-- fall-off of the boundary cell, and the fields of speed 0 keep the values of the boundary cell.
-- HLL flux, 24 x 24 x 24 cells, to t = 10, by when the gauge waves (speed sqrt(2) in flat space)
-- have left the box. The state is [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
-- Figures of merit (24 x 24 x 24 cells, 27 steps): the largest |alpha - 1|, 9.0e-4 at t = 0 and
-- 9.8e-6 at t = 10, where alpha - 1 lies in [-9.8e-6, -3.8e-6] (mean -8.2e-6), and the largest
-- departure of any other component from flat space at t = 10, 7.6e-6 (gamma_ij; K_ij 7.7e-7, beta^i
-- 6.3e-7). Lua twin of creg/rt_vacuum_einstein_gamma_driver_gauge_pulse_3x.c.

local Moments = G0.Moments

-- Physical constants (using normalized code units).
amp = 1.0e-3 -- Amplitude of the departure of the lapse from 1.
width = 1.0 -- Width of the pulse.

-- Evolution parameters.
excision_threshold = 0.0 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.OnePlusLog -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Einstein -- Spacetime evolution system.
shift_condition = G0.SpacetimeShiftCondition.GammaDriver -- Spacetime shift condition.
shift_driver_c = 0.375 -- Square of the ratio of the shift speed to the gauge speed.
shift_driver_eta = 1.0 -- Damping rate of the Gamma-driver.

-- Simulation parameters.
Nx = 24 -- Cell count (x-direction).
Ny = 24 -- Cell count (y-direction).
Nz = 24 -- Cell count (z-direction).
Lx = 8.0 -- Domain size (x-direction).
Ly = 8.0 -- Domain size (y-direction).
Lz = 8.0 -- Domain size (z-direction).
cfl_frac = 0.8 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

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
  decompCuts = { 1, 1, 1 }, -- Cuts in each coordinate direction (x-, y- and z-directions).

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

    -- Initial conditions function.
    init = function (t, xn)
      local x, y, z = xn[1], xn[2], xn[3]

      local pulse = amp * math.exp(-((x * x) + (y * y) + (z * z)) / (width * width))
      local lapse = 1.0 + pulse

      -- Derivatives of the logarithm of the lapse.
      local lapse_der_coeff = -2.0 * pulse / (width * width * lapse)

      local q = { }
      for i = 1, 64 do
        q[i] = 0.0
      end

      -- Spatial metric tensor (flat).
      q[1], q[5], q[9] = 1.0, 1.0, 1.0

      -- Lapse gauge variable.
      q[10] = lapse

      -- Lapse function derivatives.
      q[47], q[48], q[49] = lapse_der_coeff * x, lapse_der_coeff * y, lapse_der_coeff * z

      return unpack(q)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcRadiative }, upper = { type = G0.SpeciesBc.bcRadiative } }, -- Radiative boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcRadiative }, upper = { type = G0.SpeciesBc.bcRadiative } }, -- Radiative boundary conditions (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcRadiative }, upper = { type = G0.SpeciesBc.bcRadiative } } -- Radiative boundary conditions (z-direction).
  }
}

-- Run application.
momentApp:run()
