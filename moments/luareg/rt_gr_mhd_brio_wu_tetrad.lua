-- Relativistic Brio-Wu shock tube (D. S. Balsara (2001), Astrophys. J. Suppl. Ser. 132, 83, test 1)
-- for general relativistic ideal MHD on Minkowski spacetime, gas_gamma = 2: a fast rarefaction, a
-- slow compound wave, a contact, a slow shock and a fast rarefaction. HLL in the locally flat frame
-- of each face, with GLM cleaning (c_h set each step, damping 0.4; B_x is uniform in 1D); 1024
-- cells, copy boundaries, to t = 0.4. The state is sqrt(gamma)
-- [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]. Variant of rt_gr_mhd_brio_wu with the other Riemann
-- solver. Twin of rt_sr_mhd_brio_wu_hll: on the flat spacetime the GR solver takes the steps of the
-- SR one, but for the speed of the GLM correction of the first step (the speed of light here, the
-- largest speed of the initial state there). Figures of merit (1024 cells, 435 steps): L1 errors of
-- rho, p, v_x and B^y (rest-frame density and pressure, velocity and field, of the cell averages),
-- over their mean magnitudes, against rt_sr_mhd_brio_wu (HLLD) at 8192 cells, its conserved cell
-- averages averaged to 1024 cells: 2.9e-2, 3.7e-2, 7.8e-2, 2.9e-2 (rt_gr_mhd_brio_wu with the Lax
-- flux: 3.4e-2, 4.5e-2, 9.2e-2, 3.5e-2). The largest W is 1.461; B^x stays 0.5 and psi below 1e-15.
-- The cell averages of D, S_x, S_y, tau and B^y differ from those of rt_sr_mhd_brio_wu_hll by 1e-5
-- to 4e-5 in L1, over their mean magnitudes. Lua twin of creg/rt_gr_mhd_brio_wu_tetrad.c.

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Spacetime: Minkowski.
local minkowski = Moments.Spacetime.Minkowski.new { }

-- Conserved state sqrt(gamma) [D, S_i, tau, B^i, psi] of the ideal gas at (x, y, z) of the metric:
-- rest-mass density rho, pressure p, velocity vel and field mag seen by the Eulerian observer
-- (indices up), psi = 0. S_i = (rho h W^2 + B^2) v_i - (v.B) B_i and tau = rho h W^2 - p - D +
-- (B^2 (1 + v^2) - (v.B)^2) / 2, with the rest mass removed term by term: rho W (W - 1) =
-- rho W^3 v^2 / (W + 1).
local function cons_vars(x, y, z, rho, p, vel, mag)
  local spatial_metric = minkowski:spatialMetricTensor(0.0, x, y, z)
  local sqrt_det = math.sqrt(minkowski:spatialMetricDeterminant(0.0, x, y, z))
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

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 2.0 -- Adiabatic index.

rhol = 1.0 -- Left fluid mass density (rest frame).
pl = 1.0 -- Left fluid pressure.
vxl = 0.0 -- Left fluid velocity (x-direction).
vyl = 0.0 -- Left fluid velocity (y-direction).
vzl = 0.0 -- Left fluid velocity (z-direction).
Bxl = 0.5 -- Left magnetic field (x-direction).
Byl = 1.0 -- Left magnetic field (y-direction).
Bzl = 0.0 -- Left magnetic field (z-direction).

rhor = 0.125 -- Right fluid mass density (rest frame).
pr = 0.1 -- Right fluid pressure.
vxr = 0.0 -- Right fluid velocity (x-direction).
vyr = 0.0 -- Right fluid velocity (y-direction).
vzr = 0.0 -- Right fluid velocity (z-direction).
Bxr = 0.5 -- Right magnetic field (x-direction).
Byr = -1.0 -- Right magnetic field (y-direction).
Bzr = 0.0 -- Right magnetic field (z-direction).

-- Simulation parameters.
Nx = 1024 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
cfl_frac = 0.9 -- CFL coefficient.
glm_alpha = 0.4 -- Damping of the GLM correction potential.

t_end = 0.4 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM divergence cleaning.
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = "hll",
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = glm_alpha
}

momentApp = Moments.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Moments.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Spacetime.
  spacetime = Moments.Spacetime.new {
    metric = minkowski,
  },

  -- Fluid.
  gr_mhd = Moments.Species.new {
    equation = gr_mhd,

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local left = x < 0.5 * Lx
      local rho = left and rhol or rhor -- Fluid mass density (rest frame).
      local p = left and pl or pr -- Fluid pressure.
      local vx = left and vxl or vxr -- Fluid velocity (x-direction).
      local vy = left and vyl or vyr -- Fluid velocity (y-direction).
      local vz = left and vzl or vzr -- Fluid velocity (z-direction).
      local Bx = left and Bxl or Bxr -- Magnetic field (x-direction, lab frame).
      local By = left and Byl or Byr -- Magnetic field (y-direction, lab frame).
      local Bz = left and Bzl or Bzr -- Magnetic field (z-direction, lab frame).


      -- sqrt(gamma) [D, S_i, tau, B^i, psi] with the metric at the point.
      return cons_vars(x, 0.0, 0.0, rho, p, { vx, vy, vz }, { Bx, By, Bz })
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
