-- Bondi-Hoyle-Lyttleton accretion in three dimensions: the wind of a cold gas (ideal gas, gas_gamma
-- = 5/3; rest-mass density 1, velocity 0.3 along x as the Eulerian observers see it, pressure 1/60)
-- past a Kerr black hole of mass M = 1 and spin a = 0.9, for the general relativistic Euler
-- equations, with the finite-volume solver (3x, 64^3 cells) and the Lax flux with the largest speed
-- in the curved coordinates. The wind fills the box at the start; the problem has no closed
-- solution (that of Petrich, Shapiro and Teukolsky (1988) is for the stiff gas). The hole is at the
-- centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates; the cells whose centre lies
-- inside of its outer horizon are excised (spacetime.use_excision): they stay empty, and their
-- surface, the faces between a live cell and an excised one, is a copy boundary (excision_bc of the
-- equation object), so that the gas leaves through it. The wind is held at the lower x edge (fixed
-- function), and the other edges copy; to t = 10. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau],
-- momentum index down. Variant of rt_gr_euler_coord_ks_bhl_tetrad_3x with the other Riemann solver;
-- finite-volume twin of vlasov/creg/rt_dg_gr_euler_coord_ks_bhl_excision_3x.c. Figures of merit (57
-- steps): the 4520 excised cells are zero at the end; over the run the sum of the cell averages of
-- sqrt(gamma) D over the live cells changes by the factor 1.934.

local Moments = G0.Moments
local GREuler = G0.Moments.Eq.GREuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mass_bh = 1.0 -- Black-hole mass.
spin_bh = 0.9 -- Black-hole spin parameter a = J / M.
rho_wind = 1.0 -- Rest-mass density of the wind.
u_wind = 0.3 -- Velocity of the wind (x-direction), as the Eulerian observers see it.
p_wind = 1.0 / 60.0 -- Pressure of the wind.
x_up = 5.0 -- Half width of the box.

-- Simulation parameters.
Nx = 64 -- Cell count (x-direction).
Ny = 64 -- Cell count (y-direction).
Nz = 64 -- Cell count (z-direction).
cfl_frac = 0.9 -- CFL coefficient.
t_end = 10.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
eqn = GREuler.new {
  gasGamma = gas_gamma,
  rpType = "lax",
  bcExcision = G0.SpeciesBc.bcCopy, -- Boundary condition of the surface of the excised cells.
}

-- Metric of the spacetime: a black hole in Cartesian Kerr-Schild coordinates.
local metric = Moments.Spacetime.BlackHole.new { mass = mass_bh, spin = spin_bh }

momentApp = Moments.App.new {
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -x_up, -x_up, -x_up },
  upper = { x_up, x_up, x_up },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- z-direction.
    },
  },

  -- Spacetime: a black hole in Cartesian Kerr-Schild coordinates.
  spacetime = Moments.Spacetime.new {
    metric = metric,
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_euler = Moments.Species.new {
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
    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } }, -- The wind is held at the lower edge (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (y-direction).
    bcz = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (z-direction).
  },
}

-- Run application.
momentApp:run()
