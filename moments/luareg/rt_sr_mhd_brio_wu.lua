-- Special relativistic MHD: relativistic Brio-Wu shock tube (Balsara 2001, test 1): a fast
-- rarefaction, a slow compound wave, a contact, a slow shock and a fast rarefaction. HLLD fluxes
-- with GLM divergence cleaning (the defaults). Figures of merit (1024 cells, 435 steps, t = 0.4):
-- L1 errors of the cell averages of D, S_x, S_y, tau and B_y, over their mean magnitudes, against
-- this test at 8192 cells averaged to 1024: 3.4e-3, 5.2e-3, 1.1e-2, 2.6e-3, 2.3e-3 (HLL,
-- rt_sr_mhd_brio_wu_hll: 3.6e-2, 4.6e-2, 1.4e-1, 3.1e-2, 2.9e-2); the largest D is 1.033, the
-- density peak of the compound wave, which HLL and Lax smear below the left state, and the smallest
-- S_y -2.632; B_x stays 0.5 and psi 0.
-- D. S. Balsara (2001), "Total variation diminishing scheme for relativistic magnetohydrodynamics",
-- Astrophys. J. Suppl. Ser. 132, 83.

local Moments = G0.Moments
local SrMHD = G0.Moments.Eq.SrMHD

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

-- Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults).
sr_mhd = SrMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLLD,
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

  -- Fluid.
  sr_mhd = Moments.Species.new {
    equation = sr_mhd,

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

      local W = 1.0 / math.sqrt(1.0 - (vx * vx + vy * vy + vz * vz)) -- Lorentz factor.

      -- D, S, tau, B and the correction potential.
      return SrMHD.consVars(sr_mhd, rho, p / rho, W * vx, W * vy, W * vz, Bx, By, Bz, 0.0)
    end,

    evolve = true, -- Evolve species?
    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (x-direction).
  }
}

-- Run application.
momentApp:run()
