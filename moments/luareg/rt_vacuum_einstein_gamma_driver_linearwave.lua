-- Linear gravitational wave (the linear wave test of M. Alcubierre et al. (2004), Class. Quantum
-- Grav. 21, 589) for the first-order Bona-Masso vacuum Einstein equations with harmonic slicing and
-- the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to the gauge
-- speed, so mu = 0.375 alpha^2, and eta = 1): on Minkowski spacetime, g_yy = 1 + b and g_zz = 1 - b
-- with b = A sin(2 pi (x + t)), A = 1e-8, a wave that travels towards -x, with zero initial shift.
-- HLL flux, 50 cells on the periodic [-0.5, 0.5], to t = 1000 (1000 periods). The state is
-- [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
-- Figures of merit (50 cells, 52632 steps): the amplitude ratio and the phase lag (radians) at t =
-- 1000 of the sin(2 pi x) mode of b = g_yy - 1 against t = 0, and the largest |b(t = 1000) - b(t =
-- 0)| / A: 0.893, 0.545, 0.566 (100 cells: 0.983, 0.122, 0.189; 200 cells: 0.997, 0.0237, 0.0878).
-- The figures of 1 - g_zz are the same, |alpha - 1| at t = 1000 is below 3e-10, and the largest
-- |beta^x| at t = 1000 is 6.6e-13 (100 cells: 7.4e-13; 200 cells: 7.6e-13), of order A^2; beta^y
-- and beta^z stay zero. Variant of rt_vacuum_einstein_linearwave with the Gamma-driver. Lua twin of
-- creg/rt_vacuum_einstein_gamma_driver_linearwave.c.

local Moments = G0.Moments

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
amp = math.pow(10.0, -8.0) -- Wave amplitude.

-- Evolution parameters.
excision_threshold = 0.3 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.Harmonic -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Einstein -- Spacetime evolution system.
shift_condition = G0.SpacetimeShiftCondition.GammaDriver -- Spacetime shift condition.
shift_driver_c = 0.375 -- Square of the ratio of the shift speed to the gauge speed.
shift_driver_eta = 1.0 -- Damping rate of the Gamma-driver.

-- Simulation parameters.
Nx = 50 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 0.95 -- CFL coefficient.

t_end = 1000.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Metric of the spacetime.
local metric = Moments.Spacetime.Minkowski.new { }

momentApp = Moments.App.new {
  
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x- and y-directions).
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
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
      local x, y = xn[1], xn[2]

      local lapse = metric:lapseFunction(0.0, x, 0.0, 0.0)
      local shift = metric:shiftVector(0.0, x, 0.0, 0.0)
      local spatial_metric = metric:spatialMetricTensor(0.0, x, 0.0, 0.0)
      local inv_spatial_metric = metric:invSpatialMetricTensor(0.0, x, 0.0, 0.0)
      local spatial_det = metric:spatialMetricDeterminant(0.0, x, 0.0, 0.0)
      local extrinsic_curvature = metric:extrinsicCurvatureTensor(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local in_excision_region = metric:excisionRegion(0.0, x, 0.0, 0.0)

      local lapse_der = metric:lapseFunctionDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local shift_der = metric:shiftVectorDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local spatial_metric_der = metric:spatialMetricTensorDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)

      b = amp * math.sin(2.0 * pi * x)
      spatial_metric[2][2] = 1.0 + b
      spatial_metric[3][3] = 1.0 - b

      extrinsic_curvature[2][2] = -amp * pi * math.cos(2.0 * pi * x)
      extrinsic_curvature[3][3] = amp * pi * math.cos(2.0 * pi * x)

      spatial_metric_der[1][2][2] = 2.0 * amp * pi * math.cos(2.0 * pi * x)
      spatial_metric_der[1][3][3] = -2.0 * amp * pi * math.cos(2.0 * pi * x)

      spatial_det = 1.0 - (b * b)
      inv_spatial_metric[2][2] = 1.0 / (1.0 + b)
      inv_spatial_metric[3][3] = 1.0 / (1.0 - b)

      for i = 1, 3 do
        for j = 1, 3 do
          for k = 1, 3 do
            spatial_metric_der[i][j][k] = 0.5 * spatial_metric_der[i][j][k]
          end

        shift_der[i][j] = 0.5 * shift_der[i][j]
        end
      end

      for i = 1, 3 do
        lapse_der[i] = lapse_der[i] / lapse
      end

      local spatial_metric_der_raised1 = { }
      for i = 1, 3 do
        spatial_metric_der_raised1[i] = { }
        for j = 1, 3 do
          spatial_metric_der_raised1[i][j] = { }
        end
      end
      for i = 1, 3 do
        for j = 1, 3 do
          for k = 1, 3 do
            spatial_metric_der_raised1[k][i][j] = 0.0
        
            for l = 1, 3 do
              spatial_metric_der_raised1[k][i][j] = spatial_metric_der_raised1[k][i][j] + inv_spatial_metric[k][l] * spatial_metric_der[l][i][j]
            end
          end
        end
      end
  
      local spatial_metric_der_raised3 = { }
      for i = 1, 3 do
        spatial_metric_der_raised3[i] = { }
        for j = 1, 3 do
          spatial_metric_der_raised3[i][j] = { }
        end
      end
      for i = 1, 3 do
        for j = 1, 3 do
          for k = 1, 3 do
            spatial_metric_der_raised3[i][j][k] = 0.0

            for l = 1, 3 do
              spatial_metric_der_raised3[i][j][k] = spatial_metric_der_raised3[i][j][k] + inv_spatial_metric[l][k] * spatial_metric_der[i][j][l]
            end
          end
        end
      end

      local aux_vect = { }
      for i = 1, 3 do
        aux_vect[i] = 0.0

        for s = 1, 3 do
          aux_vect[i] = aux_vect[i] + spatial_metric_der_raised3[i][s][s]
          aux_vect[i] = aux_vect[i] - spatial_metric_der_raised1[s][s][i]
        end
      end

      local excision = 0.0
      if in_excision_region then
        lapse = 0.0
        for i = 1, 3 do
          shift[i] = 0.0
          lapse_der[i] = 0.0
          aux_vect[i] = 0.0
          for j = 1, 3 do
            spatial_metric[i][j] = 0.0
            extrinsic_curvature[i][j] = 0.0
            shift_der[i][j] = 0.0
            for k = 1, 3 do
              spatial_metric_der[i][j][k] = 0.0
            end
          end  
        end
        
        excision = -1.0
      else
        excision = 1.0
      end
    
      return spatial_metric[1][1], spatial_metric[1][2], spatial_metric[1][3],
        spatial_metric[2][1], spatial_metric[2][2], spatial_metric[2][3],
        spatial_metric[3][1], spatial_metric[3][2], spatial_metric[3][3],
        lapse,
        extrinsic_curvature[1][1], extrinsic_curvature[1][2], extrinsic_curvature[1][3],
        extrinsic_curvature[2][1], extrinsic_curvature[2][2], extrinsic_curvature[2][3],
        extrinsic_curvature[3][1], extrinsic_curvature[3][2], extrinsic_curvature[3][3],
        spatial_metric_der[1][1][1], spatial_metric_der[1][1][2], spatial_metric_der[1][1][3],
        spatial_metric_der[1][2][1], spatial_metric_der[1][2][2], spatial_metric_der[1][2][3],
        spatial_metric_der[1][3][1], spatial_metric_der[1][3][2], spatial_metric_der[1][3][3],
        spatial_metric_der[2][1][1], spatial_metric_der[2][1][2], spatial_metric_der[2][1][3],
        spatial_metric_der[2][2][1], spatial_metric_der[2][2][2], spatial_metric_der[2][2][3],
        spatial_metric_der[2][3][1], spatial_metric_der[2][3][2], spatial_metric_der[2][3][3],
        spatial_metric_der[3][1][1], spatial_metric_der[3][1][2], spatial_metric_der[3][1][3],
        spatial_metric_der[3][2][1], spatial_metric_der[3][2][2], spatial_metric_der[3][2][3],
        spatial_metric_der[3][3][1], spatial_metric_der[3][3][2], spatial_metric_der[3][3][3],
        lapse_der[1], lapse_der[2], lapse_der[3],
        aux_vect[1], aux_vect[2], aux_vect[3],
        shift[1], shift[2], shift[3],
        shift_der[1][1], shift_der[1][2], shift_der[1][3],
        shift_der[2][1], shift_der[2][2], shift_der[2][3],
        shift_der[3][1], shift_der[3][2], shift_der[3][3]
    end
  }
}

-- Run application.
momentApp:run()
