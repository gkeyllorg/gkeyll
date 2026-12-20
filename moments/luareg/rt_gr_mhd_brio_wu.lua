-- Relativistic Brio-Wu shock tube (D. S. Balsara (2001), Astrophys. J. Suppl. Ser. 132, 83, test
-- 1) for general relativistic ideal MHD on Minkowski spacetime, gas_gamma = 2: a fast rarefaction,
-- a slow compound wave, a contact, a slow shock and a fast rarefaction. HLL fluxes with GLM
-- cleaning (c_h set each step, damping 0.4; B_x is uniform in 1D); 1024 cells, copy boundaries, to
-- t = 0.4.
-- The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]. Lua twin of
-- creg/rt_gr_mhd_brio_wu.c and twin of rt_sr_mhd_brio_wu: on the flat spacetime the GR solver takes
-- the steps of the SR one, but for the speed of the GLM correction of the first step (the speed of
-- light here, the largest speed of the initial state there).
-- Figures of merit (1024 cells, to t = 0.4): the cell averages differ from those of
-- rt_sr_mhd_brio_wu by at most 6.5e-4 of the largest magnitude of the component (S_x); with the
-- same fixed c_h in both, by 2e-14.

local Moments = G0.Moments
local GRMHD = G0.Moments.Eq.GRMHD

-- Spacetime: Minkowski.
local minkowski = Moments.Spacetime.Minkowski.new { }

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

-- Fluid equations: HLL fluxes with GLM divergence cleaning (the defaults).
gr_mhd = GRMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLL,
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
      return GRMHD.consVars(gr_mhd, minkowski, x, 0.0, 0.0, rho, p, vx, vy, vz, Bx, By, Bz, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
