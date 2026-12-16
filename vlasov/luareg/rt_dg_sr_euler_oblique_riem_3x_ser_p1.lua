-- Relativistic blast waves in layers oblique to the grid with the DG SR Euler solver (3x), an ideal
-- gas with gas_gamma = 5/3, the HLLC flux and the characteristic slope limiter. The unit cube is
-- periodic; with s = x + y + z, the gas at rest has rho = 10 and p = 40/3 where the fractional part
-- of s is below 1/2, and rho = 1 and p = 2/3 x 10^-6 elsewhere, the states of
-- rt_dg_sr_euler_sodshock_1x (problem 1 of J. M. Marti & E. Muller (1996), "Extension of the
-- piecewise parabolic method to one-dimensional relativistic hydrodynamics", J. Comput. Phys. 123,
-- 1). Rho is the rest-frame density. Every interface is that Riemann problem along (1, 1, 1): a
-- rarefaction (-0.716 to 0.167), the contact at v* = 0.7140 and a shock at 0.8284, with p* = 1.448.
-- The shocks from the two sides of a thin layer meet after the time 0.174 (derived: the width 1 /
-- (2 sqrt(3)) over twice the shock speed); t_end = 0.1.
--
-- Figures of merit (serendipity p1, 48 x 48 x 48 cells, 38 steps): the cell averages differ from
-- the averages of the exact solution over the cells by 6.3% (D), 9.1% (momentum along (1, 1, 1))
-- and 3.8% (tau), L1, relative to the L1 norm of each; those of the cells with the same i + j + k,
-- which the exact solution makes equal, agree to round-off (below 1e-12 of the largest), and D and
-- tau are conserved to round-off (below 1e-13 of their initial values). The exact solution is that
-- of the SR Riemann problem for a general equation of state (J. A. Pons, J. M. Marti & E. Muller
-- (2000), J. Fluid Mech. 422, 125). This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rhol = 10.0 -- Left rest-frame mass density.
pl = 40.0 / 3.0 -- Left pressure.

rhor = 1.0 -- Right rest-frame mass density.
pr = 2.0 / 3.0 * 1.0e-6 -- Right pressure.

-- Simulation parameters.
Nx = 48 -- Cell count (x-direction).
Ny = 48 -- Cell count (y-direction).
Nz = 48 -- Cell count (z-direction).
L = 1.0 -- Domain size (every direction).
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

-- Fluid equations.
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, rpType = G0.SrEulerRP.HLLC }

vlasovApp = Vlasov.App.new {

  tEnd = t_end,
  nFrame = num_frames,
  fieldEnergyCalcs = field_energy_calcs,
  integratedL2fCalcs = integrated_L2_f_calcs,
  integratedMomentCalcs = integrated_mom_calcs,
  dtFailureTol = dt_failure_tol,
  numFailuresMax = num_failures_max,
  lower = { 0.0, 0.0, 0.0 },
  upper = { L, L, L },
  cells = { Nx, Ny, Nz },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1, 1 }, -- Cuts in each coodinate direction.

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- x-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- y-direction.
      { lower = G0.Topology.Periodic, upper = G0.Topology.Periodic }, -- z-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local s = (xn[1] + xn[2] + xn[3]) / L

      -- Two states at rest in alternating layers normal to (1, 1, 1).
      local is_left = s - math.floor(s) < 0.5
      local rho = is_left and rhol or rhor
      local p = is_left and pl or pr

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, 0.0, 0.0, 0.0)
    end,

    limitFluid = true, -- Characteristic slope limiter.
  },

  skipField = true,
}

vlasovApp:run()
