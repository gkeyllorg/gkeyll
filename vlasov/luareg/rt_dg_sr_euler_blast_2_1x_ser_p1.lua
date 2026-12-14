-- Strong relativistic blast wave (problem 2 of Marti & Muller 1996, problem 4 of Mignone & Bodo
-- 2005) with the DG SR Euler solver (1x, polynomial order 1, vertex positivity limiter only), an
-- ideal gas, gas_gamma = 5/3, and the HLLC flux: rho = 1, p = 1000 (left) and rho = 1, p = 0.01
-- (right), at rest, discontinuity at x = 0.5, t = 0.4. Rho is the rest-frame density. The DG twin
-- of moments/creg/rt_sr_euler_blast_2.c.
-- Exact: a rarefaction (-0.816 to 0.668), the contact at v* = 0.9604 and a shock at 0.9868, with p*
-- = 18.60 and rho = 0.09155 (left of the contact) and 10.42 in the shell between the contact and
-- the shock, which is 0.0106 wide at t = 0.4 (4 cells). The final frame (400 cells) gives rho =
-- 0.09123, p = 18.51 and v = 0.9606 on the left plateau. The shell is not resolved: its largest
-- density is 9.60, and the density falls to 0.018 just behind the contact. The L1 error of D is
-- 17%; on the same 400 cells, with one value per cell instead of two, the finite-volume twin (HLLC
-- flux) has 16%.
-- The exact solution is that of the SR Riemann problem for a general equation of state (J. A. Pons,
-- J. M. Marti & E. Muller (2000), J. Fluid Mech. 422, 125).
-- J. M. Marti & E. Muller (1996), "Extension of the piecewise parabolic method to one-dimensional
-- relativistic hydrodynamics", J. Comput. Phys. 123, 1.
-- A. Mignone & G. Bodo (2005), "An HLLC Riemann solver for relativistic flows - I. Hydrodynamics",
-- Mon. Not. R. Astron. Soc. 364, 126.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
eos = G0.SrEulerEOS.Ideal -- Equation of state.
gas_gamma = 5.0 / 3.0 -- Adiabatic index (ideal equation of state).
vdim = 3 -- Velocity dimensions of the gas (Synge equation of state).

rhol = 1.0 -- Left rest-frame mass density.
pl = 1000.0 -- Left pressure.
vxl = 0.0 -- Left velocity (x-direction).
vyl = 0.0 -- Left velocity (y-direction).

rhor = 1.0 -- Right rest-frame mass density.
pr = 0.01 -- Right pressure.
vxr = 0.0 -- Right velocity (x-direction).
vyr = 0.0 -- Right velocity (y-direction).

-- Simulation parameters.
Nx = 400 -- Cell count (x-direction).
Lx = 1.0 -- Domain size (x-direction).
x0 = 0.5 -- Initial position of the discontinuity.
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
    equation = sr_euler,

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
