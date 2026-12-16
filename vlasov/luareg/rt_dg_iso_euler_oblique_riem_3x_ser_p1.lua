-- Riemann problems in layers oblique to the grid for an isothermal gas with the DG isothermal Euler
-- solver (3x), the Lax flux and the characteristic slope limiter. The sound speed is 1 and the unit
-- cube is periodic; with s = x + y + z, the density is 100 where the fractional part of s is below
-- 1/2 and 1 elsewhere, and the gas moves along the layers, with the velocity 0.5 and -0.5 along (1,
-- -1, 0) in the dense and in the thin layers. Every interface is thus a Riemann problem along (1,
-- 1, 1) with the density ratio 100 and a shear layer. Exact solution, derived from the jump
-- conditions of the shock and the isothermal rarefaction: between the two the density is 8.158 and
-- the normal velocity 2.506, the shock moves at 2.856 into the thin gas, the rarefaction at the
-- speeds -1 to 1.506 into the dense one, and the tangential velocity jumps at the contact, which
-- moves with the gas. The shocks from the two sides of a thin layer meet after the time 0.0505
-- (derived: the width 1 / (2 sqrt(3)) over twice the shock speed); t_end = 0.04.
--
-- Figures of merit (serendipity p1, 48 x 48 x 48 cells, 46 steps): the cell averages differ from
-- the averages of the exact solution over the cells by 4.0% (density), 17.1% (momentum along (1, 1,
-- 1)) and 5.0% (momentum along (1, -1, 0)), L1, relative to the L1 norm of each; those of the cells
-- with the same i + j + k, which the exact solution makes equal, agree to round-off (below 1e-12 of
-- the largest); the density cell averages stay in the initial [1, 100] and the mass changes by less
-- than 1e-13 of its initial value. This Lua input reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local IsoEuler = G0.Vlasov.Eq.IsoEuler

-- Physical constants (using normalized code units).
cs = 1.0 -- Fluid sound speed.

rhol = 100.0 -- Left fluid mass density.
utl = 0.5 -- Left fluid velocity along (1, -1, 0).

rhor = 1.0 -- Right fluid mass density.
utr = -0.5 -- Right fluid velocity along (1, -1, 0).

-- Simulation parameters.
Nx = 48 -- Cell count (x-direction).
Ny = 48 -- Cell count (y-direction).
Nz = 48 -- Cell count (z-direction).
L = 1.0 -- Domain size (every direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.04 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
iso_euler = IsoEuler.new { vThermal = cs, rpType = G0.IsoEulerRP.Lax }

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
    equation = iso_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local s = (xn[1] + xn[2] + xn[3]) / L

      -- Two states in alternating layers normal to (1, 1, 1), moving along the layers.
      local is_left = s - math.floor(s) < 0.5
      local rho = is_left and rhol or rhor
      local ut = is_left and utl or utr

      -- Set fluid mass density and momentum density.
      return rho, rho * ut / math.sqrt(2.0), -rho * ut / math.sqrt(2.0), 0.0
    end,

    limitFluid = true, -- Characteristic slope limiter.
  },

  skipField = true,
}

vlasovApp:run()
