-- Two black holes in three dimensions for the conformal first-order Bona-Masso vacuum Einstein
-- equations: Brill-Lindquist data (time-symmetric and conformally flat, with the lapse of the
-- gkyl_gr_brill_lindquist object and zero shift) for masses 0.5 at (-2.5, 0, 0) and (2.5, 0, 0) in
-- the box [-5, 5]^3, with 1+log slicing and the shift held at zero; HLL flux, 48^3 cells, copy
-- edges, to t = 10. The cells whose centre lies within r = 2 M of a hole are excised (zero state),
-- and a cell whose lapse is below 0.3 is frozen (excision_threshold): its faces carry no waves and
-- it takes no source. The state is [gamma-tilde_ij, alpha, K_ij, D-tilde_kij, A_k, V-tilde_i,
-- beta^i, B_k^i, W, d_i W, d_i d_j W], with gamma-tilde = psi^-4 gamma, psi = det(gamma)^(1/12) and
-- W = psi^-2 of the initial data, which the equations hold fixed. Variant of
-- rt_vacuum_einstein_brill_lindquist_3x for the conformal system.
-- Figures of merit (48^3 cells, 34 steps; 64^3 cells, 45 steps, in parentheses): 704 (1824) cells
-- are excised, and 1104 (2608) are frozen at t = 0 and 1104 (2608) at t = 10. Over the cells
-- farther than 1 from every frozen cell and than 1.5 from the faces, at t = 10, the lapse lies in
-- [1.214, 1.278] ([1.204, 1.268]), and the largest |D-tilde_kij - d_k gamma-tilde_ij / 2| and |A_k
-- - d_k ln(alpha)|, by centred differences of the cell averages, are 5.4e-3 and 1.7e-2 (5.0e-3 and
-- 1.5e-2). Over the same cells the largest change of W, which the HLL flux diffuses, is 2.9e-2
-- (2.3e-2). rt_vacuum_einstein_brill_lindquist_3x gives [0.896, 1.014] ([0.892, 1.014]) for the
-- lapse. Lua twin of creg/rt_vacuum_einstein_conformal_brill_lindquist_3x.c.

local Moments = G0.Moments
local VacuumEinsteinConformal = G0.Moments.Eq.VacuumEinsteinConformal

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
      local x, y, z = xn[1], xn[2], xn[3]

      local conformal_lapse = metric:lapseFunction(0.0, x, y, z)
      local conformal_shift = metric:shiftVector(0.0, x, y, z)
      local conformal_spatial_metric = metric:spatialMetricTensor(0.0, x, y, z)
      local inv_conformal_spatial_metric = metric:invSpatialMetricTensor(0.0, x, y, z)
      local conformal_spatial_det = metric:spatialMetricDeterminant(0.0, x, y, z)
      local conformal_extrinsic_curvature = metric:extrinsicCurvatureTensor(0.0, x, y, z,
        math.pow(10.0, -8.0), math.pow(10.0, -8.0), math.pow(10.0, -8.0))
      -- The spacetime object gives minus the extrinsic curvature of York's convention,
      -- d_t gamma_ij = -2 alpha K_ij + (L_beta gamma)_ij, in which the Einstein equations are written.
      for i = 1, 3 do
        for j = 1, 3 do
          conformal_extrinsic_curvature[i][j] = -conformal_extrinsic_curvature[i][j]
        end
      end
      local in_excision_region = metric:excisionRegion(0.0, x, y, z)
      
      local conformal_lapse_der = metric:lapseFunctionDer(0.0, x, y, z,
        math.pow(10.0, -8.0), math.pow(10.0, -8.0), math.pow(10.0, -8.0))
      local conformal_shift_der = metric:shiftVectorDer(0.0, x, y, z,
        math.pow(10.0, -8.0), math.pow(10.0, -8.0), math.pow(10.0, -8.0))
      local conformal_spatial_metric_der = metric:spatialMetricTensorDer(0.0, x, y, z,
        math.pow(10.0, -8.0), math.pow(10.0, -8.0), math.pow(10.0, -8.0))
      
      local conformal_fact = metric:conformalFactor(0.0, x, y, z)
      local bssn_conformal_fact = metric:bssnConformalFactor(0.0, x, y, z)

      local conformal_fact_der = metric:conformalFactorDer(0.0, x, y, z,
        math.pow(10.0, -8.0), math.pow(10.0, -8.0), math.pow(10.0, -8.0))
      local bssn_conformal_fact_der = metric:bssnConformalFactorDer(0.0, x, y, z,
        math.pow(10.0, -8.0), math.pow(10.0, -8.0), math.pow(10.0, -8.0))
      local bssn_conformal_fact_der2 = metric:bssnConformalFactorDer2(0.0, x, y, z,
        math.pow(10.0, -4.0), math.pow(10.0, -4.0), math.pow(10.0, -4.0))
    
      for i = 1, 3 do
        conformal_fact_der[i] = conformal_fact_der[i] / conformal_fact
      end

      for i = 1, 3 do
        for j = 1, 3 do
          conformal_spatial_metric[i][j] = conformal_spatial_metric[i][j] / (conformal_fact * conformal_fact * conformal_fact * conformal_fact)
          inv_conformal_spatial_metric[i][j] = inv_conformal_spatial_metric[i][j] * (conformal_fact * conformal_fact * conformal_fact * conformal_fact)
        end
      end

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
    forceLowOrderFlux = false, -- Use HLL fluxes.
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (z-direction).
  }
}

-- Run application.
momentApp:run()
