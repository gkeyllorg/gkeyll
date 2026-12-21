-- Ideal-MHD limit of the generalized Brio-Wu Riemann problem of the 5-moment equations
-- (vlasov/creg/rt_dg_5m_riem_mhd_limit_1x.c, q_i / m_i -> infinity): the states of M. Brio and C.
-- C. Wu (1988), J. Comput. Phys. 75, 400, with gas_gamma = 5/3 in the units of the 5-moment problem
-- and the total mass density and pressure of its two species, rho = 1 + m_e / m_i, p = 1e-4, B =
-- (0.75, 0, 1) 1e-2 (left) and rho = 0.125 (1 + m_e / m_i), p = 1e-5, B = (0.75, 0, -1) 1e-2
-- (right), at rest, the jump at x = 0.5 (mu_0 = 1, m_i / m_e = 1836.2). DG MHD solver of the Vlasov
-- app (1x, serendipity p1, characteristic slope limiter and positivity limiter), HLLD fluxes, GLM
-- correction with c_h set each step, [0, 1] with 1000 cells and copy edges, to t = 10 (0.1 in the
-- units of Brio and Wu), cfl_frac 0.9.
--
-- Figures of merit (1410 steps), from the cell averages: the density lies between 0.1159 and
-- 1.0005, u_x between -0.00274 and 0.00685, the smallest u_z is -0.01610 and the smallest pressure
-- 8.804e-06. L1 differences from the finite-volume counterpart moments/creg/rt_mhd_riem.c (4000
-- cells, averaged onto these cells), over its L1 norms: density 1.5e-3, pressure 1.3e-3, B_z
-- 1.2e-3, u_x 6.8e-3 and u_z 5.9e-3. This Lua run matches the C twin
-- (vlasov/creg/rt_dg_mhd_riem_1x.c) to round-off.

local Vlasov = G0.Vlasov
local MHD = G0.Vlasov.Eq.MHD

-- Physical constants (using normalized code units).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.
mu0 = 1.0 -- Permeability of free space.

rhol = 1.0 * (1.0 + 1.0 / 1836.2) -- Left fluid mass density (ions and electrons).
pl = 1.0e-4 -- Left fluid pressure (ions and electrons).
Bzl = 1.0e-2 -- Left magnetic field (z-direction).

rhor = 0.125 * (1.0 + 1.0 / 1836.2) -- Right fluid mass density (ions and electrons).
pr = 1.0e-5 -- Right fluid pressure (ions and electrons).
Bzr = -1.0e-2 -- Right magnetic field (z-direction).

Bx = 0.75e-2 -- Magnetic field (x-direction).

-- Simulation parameters.
Nx = 1000 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x0 = 0.5 -- Initial position of the discontinuity.
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 10.0 -- Final simulation time.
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

      local rho, p, Bz = rhor, pr, Bzr
      if x < x0 then
        rho, p, Bz = rhol, pl, Bzl
      end

      -- [rho, rho u, E, B, psi] at rest, with psi = 0.
      return rho, 0.0, 0.0, 0.0, p / (gas_gamma - 1.0) + 0.5 * (Bx * Bx + Bz * Bz) / mu0, Bx, 0.0, Bz, 0.0
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
