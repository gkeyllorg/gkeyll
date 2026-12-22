-- Linear gravitational wave (the linear wave test of M. Alcubierre et al. (2004), Class. Quantum
-- Grav. 21, 589) for the conformal first-order Bona-Masso vacuum Einstein equations with harmonic
-- slicing and zero shift: on Minkowski spacetime, g_yy = 1 + b and g_zz = 1 - b with b = A sin(2 pi
-- (x + t)), A = 1e-8, a wave that travels towards -x. HLL flux, 50 cells on the periodic [-0.5,
-- 0.5], to t = 1000 (1000 periods). The state is [gamma-tilde_ij, alpha, K_ij, D-tilde_kij, A_k,
-- V-tilde_i, beta^i, B_k^i, W, d_i W, d_i d_j W], with gamma-tilde = psi^-4 gamma, psi =
-- det(gamma)^(1/12) and W = psi^-2 of the initial data, which the equations hold fixed. Variant of
-- rt_vacuum_einstein_linearwave for the conformal system.
-- Figures of merit (50 cells, 52632 steps): the amplitude ratio and the phase lag (radians) at t =
-- 1000 of the sin(2 pi x) mode of b = g_yy - 1 (physical metric g = psi^4 gamma-tilde) against t =
-- 0, and the largest |b(t = 1000) - b(t = 0)| / A: 0.893, 0.545, 0.566 (100 cells: 0.983, 0.122,
-- 0.189; 200 cells: 0.997, 0.0237, 0.0874). The figures of 1 - g_zz are the same, and |alpha - 1|
-- at t = 1000 is below 3e-10 at the three resolutions. Lua twin of
-- creg/rt_vacuum_einstein_conformal_linearwave.c.

local Moments = G0.Moments
local VacuumEinsteinConformal = G0.Moments.Eq.VacuumEinsteinConformal

-- Mathematical constants (dimensionless).
pi = math.pi

-- Physical constants (using normalized code units).
amp = math.pow(10.0, -8.0) -- Wave amplitude.

-- Evolution parameters.
excision_threshold = 0.3 -- Excision threshold (lapse).
spacetime_slicing = G0.SpacetimeSlicing.Harmonic -- Spacetime slicing condition.
spacetime_evolution = G0.SpacetimeEvolution.Einstein -- Spacetime evolution system.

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

  -- Fluid.
  fluid = Moments.Species.new {
    equation = VacuumEinsteinConformal.new {
      excisionThreshold = excision_threshold,
      spacetimeSlicing = spacetime_slicing,
      spacetimeEvolution = spacetime_evolution
    },

    hasVacuumEinsteinConformal = true,
    vacuumEinsteinConformalExcisionThreshold = excision_threshold,
    vacuumEinsteinConformalSpacetimeSlicing = spacetime_slicing,
    vacuumEinsteinConformalSpacetimeEvolution = spacetime_evolution,
  
    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local conformal_lapse = metric:lapseFunction(0.0, x, 0.0, 0.0)
      local conformal_shift = metric:shiftVector(0.0, x, 0.0, 0.0)
      local conformal_spatial_metric = metric:spatialMetricTensor(0.0, x, 0.0, 0.0)
      local inv_conformal_spatial_metric = metric:invSpatialMetricTensor(0.0, x, 0.0, 0.0)
      local conformal_spatial_det = metric:spatialMetricDeterminant(0.0, x, 0.0, 0.0)
      local conformal_extrinsic_curvature = metric:extrinsicCurvatureTensor(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local in_excision_region = metric:excisionRegion(0.0, x, 0.0, 0.0)

      local conformal_lapse_der = metric:lapseFunctionDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local conformal_shift_der = metric:shiftVectorDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local conformal_spatial_metric_der = metric:spatialMetricTensorDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)

      local conformal_fact = metric:conformalFactor(0.0, x, 0.0, 0.0)
      local bssn_conformal_fact = metric:bssnConformalFactor(0.0, x, 0.0, 0.0)

      local conformal_fact_der = metric:conformalFactorDer( 0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local bssn_conformal_fact_der = metric:bssnConformalFactorDer(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)
      local bssn_conformal_fact_der2 = metric:bssnConformalFactorDer2(0.0, x, 0.0, 0.0, 1.0, 1.0, 1.0)

      b = amp * math.sin(2.0 * pi * x)
      conformal_spatial_det = 1.0 - (b * b)
      conformal_fact = math.pow(conformal_spatial_det, 1.0 / 12.0)
      bssn_conformal_fact = 1.0 / (conformal_fact * conformal_fact)

      conformal_spatial_metric[1][1] = 1.0 / (conformal_fact * conformal_fact * conformal_fact * conformal_fact)
      conformal_spatial_metric[2][2] = (1.0 + b) / (conformal_fact * conformal_fact * conformal_fact * conformal_fact)
      conformal_spatial_metric[3][3] = (1.0 - b) / (conformal_fact * conformal_fact * conformal_fact * conformal_fact)

      conformal_extrinsic_curvature[2][2] = -amp * pi * math.cos(2.0 * pi * x)
      conformal_extrinsic_curvature[3][3] = amp * pi * math.cos(2.0 * pi * x)

      conformal_spatial_metric_der[1][2][2] = 2.0 * amp * pi * math.cos(2.0 * pi * x)
      conformal_spatial_metric_der[1][3][3] = -2.0 * amp * pi * math.cos(2.0 * pi * x)

      -- Derivatives of ln(psi), psi = det(gamma)^(1/12), and of W = psi^-2 = det(gamma)^(-1/6).
      local b_dx = 2.0 * amp * pi * math.cos(2.0 * pi * x)
      local b_dxx = -4.0 * (pi * pi) * b
      conformal_fact_der[1] = -(b * b_dx) / (6.0 * conformal_spatial_det)
      bssn_conformal_fact_der[1] = (1.0 / 3.0) * b * b_dx * math.pow(conformal_spatial_det, -7.0 / 6.0)
      bssn_conformal_fact_der2[1][1] = (1.0 / 3.0) * ((((b_dx * b_dx) + (b * b_dxx)) * math.pow(conformal_spatial_det, -7.0 / 6.0)) +
        ((7.0 / 3.0) * (b * b) * (b_dx * b_dx) * math.pow(conformal_spatial_det, -13.0 / 6.0)))

      inv_conformal_spatial_metric[1][1] = conformal_fact * conformal_fact * conformal_fact * conformal_fact
      inv_conformal_spatial_metric[2][2] = (1.0 / (1.0 + b)) * (conformal_fact * conformal_fact * conformal_fact * conformal_fact)
      inv_conformal_spatial_metric[3][3] = (1.0 / (1.0 - b)) * (conformal_fact * conformal_fact * conformal_fact * conformal_fact)

      for i = 1, 3 do
        for j = 1, 3 do
          for k = 1, 3 do
            conformal_spatial_metric_der[i][j][k] = 0.5 * conformal_spatial_metric_der[i][j][k]
            conformal_spatial_metric_der[i][j][k] = conformal_spatial_metric_der[i][j][k] / (conformal_fact * conformal_fact * conformal_fact * conformal_fact)
            conformal_spatial_metric_der[i][j][k] = conformal_spatial_metric_der[i][j][k] - (2.0 * conformal_fact_der[i] * conformal_spatial_metric[j][k]);

          end

        conformal_shift_der[i][j] = 0.5 * conformal_shift_der[i][j]
        end
      end

      for i = 1, 3 do
        conformal_lapse_der[i] = conformal_lapse_der[i] / conformal_lapse
      end

      local conformal_spatial_metric_der_raised1 = { }
      for i = 1, 3 do
        conformal_spatial_metric_der_raised1[i] = { }
        for j = 1, 3 do
          conformal_spatial_metric_der_raised1[i][j] = { }
        end
      end
      for i = 1, 3 do
        for j = 1, 3 do
          for k = 1, 3 do
            conformal_spatial_metric_der_raised1[k][i][j] = 0.0
        
            for l = 1, 3 do
              conformal_spatial_metric_der_raised1[k][i][j] = conformal_spatial_metric_der_raised1[k][i][j] + inv_conformal_spatial_metric[k][l] * conformal_spatial_metric_der[l][i][j]
            end
          end
        end
      end
  
      local conformal_spatial_metric_der_raised3 = { }
      for i = 1, 3 do
        conformal_spatial_metric_der_raised3[i] = { }
        for j = 1, 3 do
          conformal_spatial_metric_der_raised3[i][j] = { }
        end
      end
      for i = 1, 3 do
        for j = 1, 3 do
          for k = 1, 3 do
            conformal_spatial_metric_der_raised3[i][j][k] = 0.0

            for l = 1, 3 do
              conformal_spatial_metric_der_raised3[i][j][k] = conformal_spatial_metric_der_raised3[i][j][k] + inv_conformal_spatial_metric[l][k] * conformal_spatial_metric_der[i][j][l]
            end
          end
        end
      end

      local conformal_aux_vect = { }
      for i = 1, 3 do
        conformal_aux_vect[i] = 0.0

        for s = 1, 3 do
          conformal_aux_vect[i] = conformal_aux_vect[i] + conformal_spatial_metric_der_raised3[i][s][s]
          conformal_aux_vect[i] = conformal_aux_vect[i] - conformal_spatial_metric_der_raised1[s][s][i]
        end
      end

      local excision = 0.0
      if in_excision_region then
        conformal_lapse = 0.0
        conformal_fact = 0.0
        bssn_conformal_fact = 0.0
        for i = 1, 3 do
          conformal_shift[i] = 0.0
          conformal_lapse_der[i] = 0.0
          conformal_aux_vect[i] = 0.0
          conformal_fact_der[i] = 0.0
          bssn_conformal_fact_der[i] = 0.0
          for j = 1, 3 do
            conformal_spatial_metric[i][j] = 0.0
            conformal_extrinsic_curvature[i][j] = 0.0
            conformal_shift_der[i][j] = 0.0
            bssn_conformal_fact_der2[i][j] = 0.0
            for k = 1, 3 do
              conformal_spatial_metric_der[i][j][k] = 0.0
            end
          end  
        end
        
        excision = -1.0
      else
        excision = 1.0
      end
    
      return conformal_spatial_metric[1][1], conformal_spatial_metric[1][2], conformal_spatial_metric[1][3],
        conformal_spatial_metric[2][1], conformal_spatial_metric[2][2], conformal_spatial_metric[2][3],
        conformal_spatial_metric[3][1], conformal_spatial_metric[3][2], conformal_spatial_metric[3][3],
        conformal_lapse,
        conformal_extrinsic_curvature[1][1], conformal_extrinsic_curvature[1][2], conformal_extrinsic_curvature[1][3],
        conformal_extrinsic_curvature[2][1], conformal_extrinsic_curvature[2][2], conformal_extrinsic_curvature[2][3],
        conformal_extrinsic_curvature[3][1], conformal_extrinsic_curvature[3][2], conformal_extrinsic_curvature[3][3],
        conformal_spatial_metric_der[1][1][1], conformal_spatial_metric_der[1][1][2], conformal_spatial_metric_der[1][1][3],
        conformal_spatial_metric_der[1][2][1], conformal_spatial_metric_der[1][2][2], conformal_spatial_metric_der[1][2][3],
        conformal_spatial_metric_der[1][3][1], conformal_spatial_metric_der[1][3][2], conformal_spatial_metric_der[1][3][3],
        conformal_spatial_metric_der[2][1][1], conformal_spatial_metric_der[2][1][2], conformal_spatial_metric_der[2][1][3],
        conformal_spatial_metric_der[2][2][1], conformal_spatial_metric_der[2][2][2], conformal_spatial_metric_der[2][2][3],
        conformal_spatial_metric_der[2][3][1], conformal_spatial_metric_der[2][3][2], conformal_spatial_metric_der[2][3][3],
        conformal_spatial_metric_der[3][1][1], conformal_spatial_metric_der[3][1][2], conformal_spatial_metric_der[3][1][3],
        conformal_spatial_metric_der[3][2][1], conformal_spatial_metric_der[3][2][2], conformal_spatial_metric_der[3][2][3],
        conformal_spatial_metric_der[3][3][1], conformal_spatial_metric_der[3][3][2], conformal_spatial_metric_der[3][3][3],
        conformal_lapse_der[1], conformal_lapse_der[2], conformal_lapse_der[3],
        conformal_aux_vect[1], conformal_aux_vect[2], conformal_aux_vect[3],
        conformal_shift[1], conformal_shift[2], conformal_shift[3],
        conformal_shift_der[1][1], conformal_shift_der[1][2], conformal_shift_der[1][3],
        conformal_shift_der[2][1], conformal_shift_der[2][2], conformal_shift_der[2][3],
        conformal_shift_der[3][1], conformal_shift_der[3][2], conformal_shift_der[3][3],
        bssn_conformal_fact,
        bssn_conformal_fact_der[1], bssn_conformal_fact_der[2], bssn_conformal_fact_der[3],
        bssn_conformal_fact_der2[1][1], bssn_conformal_fact_der2[1][2], bssn_conformal_fact_der2[1][3],
        bssn_conformal_fact_der2[2][1], bssn_conformal_fact_der2[2][2], bssn_conformal_fact_der2[2][3],
        bssn_conformal_fact_der2[3][1], bssn_conformal_fact_der2[3][2], bssn_conformal_fact_der2[3][3]
    end,

    evolve = true, -- Evolve species?
    forceLowOrderFlux = false -- Use HLL fluxes.
  }
}

-- Run application.
momentApp:run()
