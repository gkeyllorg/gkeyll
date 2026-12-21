-- Bondi-Hoyle-Lyttleton accretion in three dimensions: the wind of a cold gas (ideal gas, gas_gamma
-- = 5/3; rest-mass density 1, velocity 0.3 along x as the Eulerian observers see it, pressure 1/60)
-- past a Kerr black hole of mass M = 1 and spin a = 0.9, for the general relativistic Euler
-- equations, with the DG solver (3x, serendipity p1, 32^3 cells, characteristic slope limiter,
-- positivity limiter, geometric source inside each stage) and the Lax flux with the largest speed
-- in the curved coordinates. The wind fills the box at the start; the problem has no closed
-- solution (that of Petrich, Shapiro and Teukolsky (1988) is for the stiff gas). The hole is at the
-- centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates; the cells whose centre lies
-- inside of its outer horizon are excised (spacetime.use_excision): they stay empty, and their
-- surface, the faces between a live cell and an excised one, is a copy boundary (bc_excision), so
-- that the gas leaves through it. The wind is held at the lower x edge (fixed function), and the
-- other edges copy; to t = 10. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index
-- down. Variant of rt_dg_gr_euler_coord_ks_bhl_excision_tetrad_3x with the other Riemann solver; DG
-- twin of moments/creg/rt_gr_euler_coord_ks_bhl_3x.c. Figures of merit (187 steps): the 544 excised
-- cells are zero at the end; over the run the sum of the cell averages of sqrt(gamma) D over the
-- live cells changes by the factor 1.906; at t = 10 the cell averages differ from those of the
-- finite-volume twin (64^3 cells, averaged over groups of eight) by 2.3e-2, 3.2e-2, 2.9e-2 in L1
-- (sqrt(gamma) D, the three components of sqrt(gamma) S, sqrt(gamma) tau), relative to the L1 norms
-- of the twin's.

local Vlasov = G0.Vlasov
local GREuler = G0.Vlasov.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
rho_wind = 1.0 -- Rest-mass density of the wind.
u_wind = 0.3 -- Velocity of the wind (x-direction), as the Eulerian observers see it.
p_wind = 1.0 / 60.0 -- Pressure of the wind.
x_up = 5.0 -- Half width of the box.

-- Simulation parameters.
Nx = 32 -- Cell count (x-direction).
Ny = 32 -- Cell count (y-direction).
Nz = 32 -- Cell count (z-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate integrated L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
eqn = GREuler.new { gasGamma = gas_gamma, rpType = "lax" }

-- Metric of the spacetime: a black hole in Cartesian Kerr-Schild coordinates.
local metric = Vlasov.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh }

vlasovApp = Vlasov.App.new {
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up, -x_up },
  upper = { x_up, x_up, x_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,
  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates.
  spacetime = Vlasov.Spacetime.new {
    metric = metric,
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_euler = Vlasov.FluidSpecies.new {
    equation = eqn,
    -- Initial conditions: the wind.
    init = function (t, xn)
      local x, y, z = xn[1], xn[2], xn[3]

      -- The state is sqrt(gamma) (D, S_i, tau); points of the excision region start empty.
      if metric:excisionRegion(0.0, x, y, z) then
        return 0.0, 0.0, 0.0, 0.0, 0.0
      end

      local spatial_metric = metric:spatialMetricTensor(0.0, x, y, z)
      local sqrt_det = math.sqrt(metric:spatialMetricDeterminant(0.0, x, y, z))

      local vel = { u_wind, 0.0, 0.0 } -- Velocity seen by the Eulerian observer (index up).
      local cov_vel = { 0.0, 0.0, 0.0 } -- Velocity (index down).
      local v_sq = 0.0
      for i = 1, 3 do
        for j = 1, 3 do
          cov_vel[i] = cov_vel[i] + spatial_metric[i][j] * vel[j]
        end
        v_sq = v_sq + cov_vel[i] * vel[i]
      end

      local W = 1.0 / math.sqrt(1.0 - v_sq) -- Lorentz factor.
      local hm1 = (gas_gamma / (gas_gamma - 1.0)) * (p_wind / rho_wind) -- Specific enthalpy less one.

      local rho_rel = sqrt_det * rho_wind * W -- Relativistic mass density.
      local mom_x = sqrt_det * rho_wind * (1.0 + hm1) * (W * W) * cov_vel[1] -- Momentum density (x-direction, index down).
      local mom_y = sqrt_det * rho_wind * (1.0 + hm1) * (W * W) * cov_vel[2] -- Momentum density (y-direction, index down).
      local mom_z = sqrt_det * rho_wind * (1.0 + hm1) * (W * W) * cov_vel[3] -- Momentum density (z-direction, index down).
      -- Energy density less the relativistic mass density, rho h W^2 - p - rho W, with the rest
      -- mass removed term by term: rho W (W - 1) = rho W^3 v^2 / (W + 1).
      local Etot = sqrt_det * ((rho_wind * W * (W * W) * v_sq / (W + 1.0)) + (rho_wind * hm1 * (W * W)) - p_wind)

      return rho_rel, mom_x, mom_y, mom_z, Etot
    end,
    limitFluid = true, -- Characteristic slope limiter.
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } }, -- The wind is held at the lower edge (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (z-direction).
    bcExcision = G0.SpeciesBc.bcCopy, -- Boundary condition of the surface of the excised cells.
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
