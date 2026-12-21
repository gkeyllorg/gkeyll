-- Brio & Wu (1988) shock tube with the DG MHD solver (1x, polynomial order 1, characteristic slope
-- limiter and positivity limiter), gas_gamma = 2, B_x = 0.75, the HLLD flux (Miyoshi & Kusano 2005)
-- and the GLM correction with c_h set each step: rho = 1, p = 1, B_y = 1 (left) and rho = 0.125,
-- p = 0.1, B_y = -1 (right), at rest, discontinuity at x = 0.5, t = 0.1. The DG twin of
-- moments/creg/rt_mhd_brio_wu.c and the Lua twin of vlasov/creg/rt_dg_mhd_brio_wu_1x.c.
--
-- Figures of merit (serendipity p1, 400 cells, 603 steps): L1 errors of the cell averages, over the
-- mean magnitude, against rt_mhd_brio_wu.c at 10000 cells averaged to 400: rho 4.0e-3, u_x 1.9e-2,
-- u_y 1.5e-2, p 3.6e-3, B_y 3.1e-3 (rt_mhd_brio_wu.c at 400 cells: 4.7e-3, 2.1e-2, 1.9e-2, 4.4e-3,
-- 3.7e-3). The density peak of the compound wave is 0.787 at x = 0.471 and the largest u_x 0.638.
-- The mass and the energy change by less than 3e-14 of their initial values, B_x stays 0.75 and
-- psi 0, and the momenta change by the boundary fluxes, (0.9, -1.5) times t.
-- M. Brio & C. C. Wu (1988), "An upwind differencing scheme for the equations of ideal
-- magnetohydrodynamics", J. Comput. Phys. 75, 400.
-- T. Miyoshi & K. Kusano (2005), "A multi-state HLL approximate Riemann solver for ideal
-- magnetohydrodynamics", J. Comput. Phys. 208, 315.

local Vlasov = G0.Vlasov
local MHD = G0.Vlasov.Eq.MHD

-- Physical constants (using normalized code units).
gas_gamma = 2.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rhol = 1.0 -- Left fluid mass density.
pl = 1.0 -- Left fluid pressure.
Byl = 1.0 -- Left magnetic field (y-direction).

rhor = 0.125 -- Right fluid mass density.
pr = 0.1 -- Right fluid pressure.
Byr = -1.0 -- Right magnetic field (y-direction).

Bx = 0.75 -- Magnetic field (x-direction).

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x0 = 0.5 -- Initial position of the discontinuity.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.1 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations: GLM with c_h set each step (glmCh = 0).
mhd = MHD.new { gasGamma = gas_gamma, mu0 = mu0, rpType = G0.MHDRP.HLLD, divergenceConstraint = G0.DivB.GLM }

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
  fluid = Vlasov.FluidSpecies.new {
    equation = mhd,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p, By = rhor, pr, Byr
      if x < x0 then
        rho, p, By = rhol, pl, Byl
      end

      -- [rho, rho u, E, B, psi] at rest, with psi = 0.
      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * (Bx * Bx + By * By) / mu0, Bx, By, 0.0, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
