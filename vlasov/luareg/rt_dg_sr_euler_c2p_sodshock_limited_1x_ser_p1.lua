-- Relativistic blast wave (problem 1 of Marti & Muller 1996, problem 3 of Mignone & Bodo 2005) with
-- the DG special relativistic Euler solver on a mapped grid (1x), an ideal gas, the HLLC flux and
-- the characteristic slope limiter: rt_dg_sr_euler_c2p_sodshock_1x.c with limit_fluid. The
-- computational interval [-1, 1] is mapped onto [0, 1] by the affine map x = 0.5 xi + 0.5 (the
-- Jacobian of the map is 0.5); gas_gamma = 5/3, rho = 10, p = 40/3 (left) and rho = 1,
-- p = 2/3 x 10^-6 (right), at rest, with rho the rest-frame mass density, discontinuity at x = 0.5,
-- copy boundaries, t = 0.4; the reference is the exact solution. The limiter acts on the state
-- without the Jacobian and keeps the cell averages of the evolved state. Exact: a rarefaction, the
-- contact at v* = 0.7140 and a shock at the speed 0.8284 (at x = 0.8314), with p* = 1.448 and rho =
-- 2.639 (left of the contact) and 5.071 (right). Figures of merit (serendipity p1, 400 cells, 494
-- steps): the cell averages of the primitive variables differ from the exact cell averages by
-- 2.2e-2 (density), 2.6e-3 (velocity) and 1.3e-2 (pressure) on average (1.9e-2, 1.9e-3 and 1.1e-2
-- without the limiter), and the L1 error of D is 0.49% (0.42%); the density cell averages stay
-- within the initial range [1, 10] to round-off (below 1e-12), where without the limiter the
-- largest is 10.05; the medians of the cell averages between the contact and the shock are rho =
-- 5.063, p = 1.448 and v = 0.7140, and between the tail of the rarefaction and the contact rho =
-- 2.638; the shock (rho = 3.035, the mean of the two sides) is at x = 0.8329; D and tau change by
-- less than 3e-14 of their initial values. The exact solution is that of the SR Riemann problem for
-- a general equation of state (J. A. Pons, J. M. Marti & E. Muller (2000), J. Fluid Mech. 422,
-- 125).
--
-- J. M. Marti & E. Muller (1996), "Extension of the piecewise parabolic method to one-dimensional
-- relativistic hydrodynamics", J. Comput. Phys. 123, 1.
--
-- A. Mignone & G. Bodo (2005), "An HLLC Riemann solver for relativistic flows - I. Hydrodynamics",
-- Mon. Not. R. Astron. Soc. 364, 126.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Ideal -- Equation of state.
gas_gamma = 5.0 / 3.0 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rhol = 10.0 -- Left rest-frame mass density.
pl = 40.0 / 3.0 -- Left pressure.
vxl = 0.0 -- Left velocity (x-direction).
vyl = 0.0 -- Left velocity (y-direction).

rhor = 1.0 -- Right rest-frame mass density.
pr = 2.0e-6 / 3.0 -- Right pressure.
vxr = 0.0 -- Right velocity (x-direction).
vyr = 0.0 -- Right velocity (y-direction).

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 2.0 -- Domain size (x-direction, computational).
x0 = 0.5 -- Initial position of the discontinuity (physical coordinate).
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

-- Fluid equations.
sr_euler = SrEuler.new { eos = eos, gasGamma = gas_gamma, vdim = vdim, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { -0.5 * Lx },
  upper = { 0.5 * Lx },
  cells = { Nx },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1 }, -- Cuts in each coodinate direction (x-direction only).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    -- Affine map of the computational interval [-1, 1] onto the physical interval [0, 1].
    mapc2p = function (t, zc)
      local x = zc[1]

      return (0.5 * x) + 0.5
    end,

    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,
    limitFluid = true, -- Characteristic slope limiter.

    -- Initial conditions function.
    init = function (t, xn)
      local x = xn[1]

      local rho, p, vx, vy = rhor, pr, vxr, vyr
      if x < x0 then
        rho, p, vx, vy = rhol, pl, vxl, vyl
      end

      local W = 1.0 / math.sqrt(1.0 - vx * vx - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Boundary conditions (x-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
