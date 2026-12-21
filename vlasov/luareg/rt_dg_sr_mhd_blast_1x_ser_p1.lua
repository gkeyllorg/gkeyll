-- Mildly relativistic blast wave with the DG SR MHD solver (1x, polynomial order 1, characteristic
-- slope limiter and positivity limiter): test 2 of Balsara (2001), with a field out of the plane of
-- the discontinuity; the HLLD flux and the GLM correction. The DG twin of
-- moments/creg/rt_sr_mhd_blast_1d.c. D. Balsara (2001), "Total variation diminishing scheme for
-- relativistic magnetohydrodynamics", Astrophys. J. Suppl. 132, 83.
--
-- Figures of merit (serendipity p1, 512 cells, 669 steps): L1 errors of D, S_x, S_y, tau and B_y,
-- over their mean magnitudes, relative to a finite-volume run of the twin with 4096 cells averaged
-- to the cells here: 1.6e-2, 4.2e-3, 6.3e-3, 2.1e-3 and 3.4e-3 (the twin: 1.5e-2, 4.2e-3, 6.1e-3,
-- 2.2e-3 and 3.3e-3 with 512 cells, 7.0e-3, 1.7e-3, 2.6e-3, 9.0e-4 and 1.4e-3 with 1024). D and tau
-- change by less than 3e-14 of their initial values, B_x stays uniform and psi 0. This Lua run
-- matches the C twin (vlasov/creg/rt_dg_sr_mhd_blast_1x.c) bit for bit.

local Vlasov = G0.Vlasov
local SrMHD = G0.Vlasov.Eq.SrMHD

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rhol = 1.0 -- Left fluid mass density (rest frame).
pl = 30.0 -- Left fluid pressure.
vxl = 0.0 -- Left fluid velocity (x-direction).
vyl = 0.0 -- Left fluid velocity (y-direction).
vzl = 0.0 -- Left fluid velocity (z-direction).
Bxl = 5.0 -- Left magnetic field (x-direction).
Byl = 6.0 -- Left magnetic field (y-direction).
Bzl = 6.0 -- Left magnetic field (z-direction).

rhor = 1.0 -- Right fluid mass density (rest frame).
pr = 1.0 -- Right fluid pressure.
vxr = 0.0 -- Right fluid velocity (x-direction).
vyr = 0.0 -- Right fluid velocity (y-direction).
vzr = 0.0 -- Right fluid velocity (z-direction).
Bxr = 5.0 -- Right magnetic field (x-direction).
Byr = 0.7 -- Right magnetic field (y-direction).
Bzr = 0.7 -- Right magnetic field (z-direction).

-- Simulation parameters.
Nx = 512 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.4 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults).
sr_mhd = SrMHD.new {
  eos = G0.SrEulerEOS.Ideal,
  gasGamma = gas_gamma,
  rpType = G0.SrMHDRP.HLLD,
  divergenceConstraint = G0.DivB.GLM,
  glmAlpha = 0.4,
}

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0 },
  upper = { Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  sr_mhd = Vlasov.FluidSpecies.new {
    equation = sr_mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p = rhor, pr -- Fluid mass density (rest frame) and pressure.
      local vx, vy, vz = vxr, vyr, vzr -- Fluid velocity.
      local Bx, By, Bz = Bxr, Byr, Bzr -- Magnetic field (lab frame).
      if x < 0.5 * Lx then
        rho, p = rhol, pl
        vx, vy, vz = vxl, vyl, vzl
        Bx, By, Bz = Bxl, Byl, Bzl
      end

      local W = 1.0 / math.sqrt(1.0 - (vx * vx + vy * vy + vz * vz)) -- Lorentz factor.
      local ux, uy, uz = W * vx, W * vy, W * vz -- Four-velocity (spatial part).

      -- D, S, tau, B and the correction potential.
      return SrMHD.consVars(sr_mhd, rho, p / rho, ux, uy, uz, Bx, By, Bz, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
