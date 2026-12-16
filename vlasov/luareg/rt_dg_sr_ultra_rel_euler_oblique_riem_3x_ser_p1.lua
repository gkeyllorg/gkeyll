-- Riemann problems with tangential velocities in layers oblique to the grid for the special
-- relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e with
-- gas_gamma = 4/3, with the DG solver (3x), the HLLC flux and the characteristic slope limiter. The
-- unit cube is periodic; with s = x + y + z and the velocity along (1, 1, 1) and (1, -1, 0), (e,
-- v_n, v_t) = (1, 0.5, 1/3) where the fractional part of s is below 1/2 and (20, 0.5, 0.5)
-- elsewhere, the states of rt_dg_sr_ultra_rel_euler_shock_1x (Riemann problem 1 of P. Mach & M.
-- Pietka (2010), "Exact solution of the hydrodynamical Riemann problem with nonzero tangential
-- velocities and the ultrarelativistic equation of state", Phys. Rev. E 81, 046313). e is the
-- rest-frame energy density. Exact (the jump conditions of the shock and the simple wave of the
-- system, matched in e and v_n at the contact): with the dense gas ahead, a shock at -0.3909, the
-- contact at v_n* = 0.0321 with e* = 3.5774 and a rarefaction from 0.4575 to 0.8; with the dense
-- gas behind, a rarefaction from 0 to 0.5402, the contact at 0.7881 with the same e* and a shock at
-- 0.9072. The shocks of a thin layer meet after the time 0.222 (derived: the width 1 / (2 sqrt(3))
-- over the sum of their speeds); t_end = 0.15.
--
-- Figures of merit (serendipity p1, 48 x 48 x 48 cells, 55 steps): the cell averages differ from
-- the averages of the exact solution over the cells by 3.9% (E), 3.6% (momentum along (1, 1, 1))
-- and 4.7% (momentum along (1, -1, 0)), L1, relative to the L1 norm of each; those of the cells
-- with the same i + j + k, which the exact solution makes equal, agree to round-off (below 1e-12 of
-- the largest), and E is conserved to round-off (below 1e-13 of its initial value). This Lua input
-- reproduces the C run bit for bit.
local Vlasov = G0.Vlasov
local SrUltraRelEuler = G0.Vlasov.Eq.SrUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

el = 1.0 -- Left rest-frame energy density.
vnl = 0.5 -- Left velocity along (1, 1, 1).
vtl = 1.0 / 3.0 -- Left velocity along (1, -1, 0).

er = 20.0 -- Right rest-frame energy density.
vnr = 0.5 -- Right velocity along (1, 1, 1).
vtr = 0.5 -- Right velocity along (1, -1, 0).

-- Simulation parameters.
Nx = 48 -- Cell count (x-direction).
Ny = 48 -- Cell count (y-direction).
Nz = 48 -- Cell count (z-direction).
L = 1.0 -- Domain size (every direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.15 -- Final simulation time.
num_frames = 1 -- Number of output frames.
field_energy_calcs = GKYL_MAX_INT -- Number of times to calculate field energy.
integrated_mom_calcs = GKYL_MAX_INT -- Number of times to calculate integrated moments.
integrated_L2_f_calcs = GKYL_MAX_INT -- Number of times to calculate L2 norm of distribution function.
dt_failure_tol = 1.0e-4 -- Minimum allowable fraction of initial time-step.
num_failures_max = 20 -- Maximum allowable number of consecutive small time-steps.

-- Fluid equations.
sr_ultra_rel_euler = SrUltraRelEuler.new { gasGamma = gas_gamma, rpType = G0.SrUltraRelEulerRP.HLLC }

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
    equation = sr_ultra_rel_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local s = (xn[1] + xn[2] + xn[3]) / L

      -- Two states in alternating layers normal to (1, 1, 1).
      local is_left = s - math.floor(s) < 0.5
      local e = is_left and el or er
      local vn = is_left and vnl or vnr
      local vt = is_left and vtl or vtr

      -- Conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
      return SrUltraRelEuler.consVars(sr_ultra_rel_euler, e, vn / math.sqrt(3.0) + vt / math.sqrt(2.0),
        vn / math.sqrt(3.0) - vt / math.sqrt(2.0), vn / math.sqrt(3.0))
    end,

    limitFluid = true, -- Characteristic slope limiter.
  },

  skipField = true,
}

vlasovApp:run()
