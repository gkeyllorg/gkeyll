-- 2D Bondi-Hoyle-Lyttleton accretion problem onto a static (Schwarzschild) black hole in Cartesian
-- Kerr-Schild coordinates, for general relativistic ideal MHD: the wind of
-- rt_gr_coord_ks_bhl_static_tetrad with a field along it, sqrt(gamma) B^x = B0 = 0.2 (without
-- divergence; plasma beta 2.5 in the wind). Based on the analytical solution for stiff relativistic
-- fluids of L. I. Petrich, S. L. Shapiro and S. A. Teukolsky (1988), "Accretion onto a moving black
-- hole: An exact solution", Physical Review Letters, Volume 60 (18): 1781-1784. The wind fills the
-- domain at the start. Uses HLLD in the locally flat frame of each face with GLM cleaning (c_h set
-- each step, no damping); cells in the excision region (inside the horizon) are masked. Variant of
-- rt_gr_mhd_coord_ks_bhl_static with the other Riemann solver; GR MHD twin of
-- rt_gr_coord_ks_bhl_static_tetrad. Figures of merit (256 x 256 cells, 940 steps, t = 15): the
-- densitized rest mass sqrt(gamma) D peaks at 29.0 at the outflow edge x = 4.99, on the flanks of
-- the wake (y = 2.00, 3.00); at x = 4.5 the flanks have 23.3 (y = 1.98 and 3.02) around 13.2 on the
-- axis: the field along the wind splits the shock cone of rt_gr_coord_ks_bhl_static_tetrad, which
-- peaks on the axis. The smallest sqrt(gamma) D outside the horizon is 2.15, max
-- |sqrt(gamma) psi| = 0.38 and max |sqrt(gamma) B| = 2.37; the median of |div(sqrt(gamma) B)|
-- dx/|sqrt(gamma) B| (central differences) is 3.1e-3 (95th percentile 1.1e-2), and the total rest
-- mass grows from 87.8 to 118.8. The wake is unstable to antisymmetric (flip-flop) modes, which
-- grow from round-off (at t = 15 the state differs from its mirror image in y by 2% of the peak
-- density; the Lax flux of rt_gr_mhd_coord_ks_bhl_static damps them): the details of the final
-- state depend on round-off.
-- Lua twin of creg/rt_gr_mhd_coord_ks_bhl_static_tetrad.c.

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rho_wind = 3.0 -- Fluid mass density of the wind.
u_wind = 0.3 -- Fluid velocity of the wind.
p_wind = 0.05 -- Fluid pressure of the wind.
mag0 = 0.2 -- Densitized field of the wind, sqrt(gamma) B^x.

-- Spacetime parameters (using geometric units).
mass = 0.3 -- Mass of the black hole.
spin = 0.0 -- Spin of the black hole.

pos_x = 2.5 -- Position of the black hole (x-direction).
pos_y = 2.5 -- Position of the black hole (y-direction).
pos_z = 0.0 -- Position of the black hole (z-direction).

-- Simulation parameters.
Nx = 256 -- Cell count (x-direction).
Ny = 256 -- Cell count (y-direction).
Lx = 5.0 -- Domain size (x-direction).
Ly = 5.0 -- Domain size (y-direction).
cfl_frac = 0.7 -- CFL coefficient (at most 0.7 with GLM in 2D, see gkyl_wv_mhd.h).

t_end = 15.0 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Geometry: black hole in Cartesian Kerr-Schild coordinates.
local black_hole = Moments.Spacetime.BlackHole.new { mass = mass, spin = spin, posX = pos_x, posY = pos_y, posZ = pos_z }

-- Conserved state sqrt(gamma) [D, S_i, tau, B^i, psi] of the ideal gas at (x, y, z) of the metric:
-- rest-mass density rho, pressure p, velocity vel and field mag seen by the Eulerian observer
-- (indices up), psi = 0. S_i = (rho h W^2 + B^2) v_i - (v.B) B_i and tau = rho h W^2 - p - D +
-- (B^2 (1 + v^2) - (v.B)^2) / 2, with the rest mass removed term by term: rho W (W - 1) =
-- rho W^3 v^2 / (W + 1).
local function cons_vars(x, y, z, rho, p, vel, mag)
  local spatial_metric = black_hole:spatialMetricTensor(0.0, x, y, z)
  local sqrt_det = math.sqrt(black_hole:spatialMetricDeterminant(0.0, x, y, z))
  local cov_vel = { 0.0, 0.0, 0.0 } -- Velocity (index down).
  local cov_mag = { 0.0, 0.0, 0.0 } -- Field (index down).
  local v_sq, b_sq, v_dot_b = 0.0, 0.0, 0.0
  for i = 1, 3 do
    for j = 1, 3 do
      cov_vel[i] = cov_vel[i] + spatial_metric[i][j] * vel[j]
      cov_mag[i] = cov_mag[i] + spatial_metric[i][j] * mag[j]
    end
    v_sq = v_sq + cov_vel[i] * vel[i]
    b_sq = b_sq + cov_mag[i] * mag[i]
    v_dot_b = v_dot_b + cov_vel[i] * mag[i]
  end
  local W = 1.0 / math.sqrt(1.0 - v_sq) -- Lorentz factor.
  local hm1 = (gas_gamma / (gas_gamma - 1.0)) * (p / rho) -- Specific enthalpy less one.
  local rho_h_W_sq = rho * (1.0 + hm1) * W * W
  local mom = { 0.0, 0.0, 0.0 }
  for i = 1, 3 do
    mom[i] = sqrt_det * ((rho_h_W_sq + b_sq) * cov_vel[i] - v_dot_b * cov_mag[i])
  end
  local tau = sqrt_det * ((rho * W * W * W * v_sq / (W + 1.0)) + (rho * hm1 * W * W) - p +
    0.5 * (b_sq * (1.0 + v_sq) - v_dot_b * v_dot_b))
  return sqrt_det * rho * W, mom[1], mom[2], mom[3], tau, sqrt_det * mag[1], sqrt_det * mag[2],
    sqrt_det * mag[3], 0.0
end

-- Fluid equations: GLM cleaning (c_h set each step, no damping).
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "hlld",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.0
}

momentApp = Moments.App.new {
  
  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0 },
  upper = { Lx, Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).
  
  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = black_hole,
    excision = true, -- Excise the cells in the excision region of the spacetime.
  },

  -- Fluid.
  gr_mhd = Moments.Species.new {
    equation = gr_mhd,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]
      
      local rho = 0.0
      local u = 0.0
      local p = 0.0
    
      rho = rho_wind -- Fluid mass density.
      u = u_wind -- Fluid velocity.
      p = p_wind -- Fluid pressure.

      local spatial_det = black_hole:spatialMetricDeterminant(0.0, x, y, 0.0)
      local in_excision_region = black_hole:excisionRegion(0.0, x, y, 0.0)

      -- The state is sqrt(gamma) [D, S_i, tau, B^i, psi]; cells in the excision region start empty.
      if in_excision_region then
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
      end

      -- Velocity v^x of the wind and field B^x = B0 / sqrt(gamma) seen by the Eulerian observer.
      return cons_vars(x, y, 0.0, rho, p, { u, 0.0, 0.0 }, { mag0 / math.sqrt(spatial_det), 0.0, 0.0 })
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcFixedFunc }, upper = { type = G0.SpeciesBc.bcCopy } }, -- The wind is held at the lower edge; copy at the upper edge (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  }
}

-- Run application.
momentApp:run()
