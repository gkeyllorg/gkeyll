-- Brio & Wu (1988) shock tube with the DG MHD solver (1x, polynomial order 1, characteristic slope
-- limiter and positivity limiter), gas_gamma = 2, B_x = 0.75, the Roe flux (Cargo & Gallice 1997)
-- and the GLM correction with c_h set each step: rho = 1, p = 1, B_y = 1 (left) and rho = 0.125,
-- p = 0.1, B_y = -1 (right), at rest, discontinuity at x = 0.5, t = 0.1. Variant of
-- rt_dg_mhd_brio_wu_1x (HLLD flux) with the Roe Riemann solver; the DG twin of
-- moments/creg/rt_mhd_brio_wu.c. Lua twin of creg/rt_dg_mhd_brio_wu_roe_1x.c.
--
-- Figures of merit (serendipity p1, 400 cells, 603 steps): the L1 differences of the cell averages
-- of the density and of B_y from the last frame of rt_dg_mhd_brio_wu_1x, over the mean magnitude of
-- each there, are 5.0e-4 and 5.2e-4.
-- M. Brio & C. C. Wu (1988), "An upwind differencing scheme for the equations of ideal
-- magnetohydrodynamics", J. Comput. Phys. 75, 400.
-- P. Cargo & G. Gallice (1997), "Roe matrices for ideal MHD and systematic construction of Roe
-- matrices for systems of conservation laws", J. Comput. Phys. 136, 446.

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
mhd = MHD.new { gasGamma = gas_gamma, mu0 = mu0, rpType = G0.MHDRP.Roe, divergenceConstraint = G0.DivB.GLM }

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
