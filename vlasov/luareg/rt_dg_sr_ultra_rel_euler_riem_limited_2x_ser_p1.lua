-- Two-dimensional Riemann problem for the special relativistic Euler equations of an
-- ultra-relativistic gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (2x,
-- polynomial order 1, characteristic slope limiter (limit_fluid) and vertex positivity limiter) and
-- the HLLC flux, on [-1, 1]^2 with 128 x 128 cells to t = 0.8: rt_dg_sr_ultra_rel_euler_riem_2x
-- with the slope limiter. The pressures and velocities are those of the problem of Del Zanna &
-- Bucciantini (2002) (rt_dg_sr_euler_riem_2x) with e = 3 p. Quadrants (e, v_x, v_y): (8.288961e-3,
-- 0, 0) for x, y > 0; (3, 0.99, 0) for x < 0 < y; (3, 0, 0) for x, y < 0; (3, 0, 0.99) for y < 0 <
-- x. e is the rest-frame energy density.
-- In the final frame (cell averages) e ranges from 8.29e-3, the smallest initial value, to 575
-- (8.24e-3 to 549 without the limiter) and the largest Lorentz factor is 7.71 (8.16 without); on
-- the diagonal at x = y = -0.2 the Lorentz factor is 3.61 (e = 1.31), against 6.33 without the
-- limiter and 4.36 with the Lax flux (rt_dg_sr_ultra_rel_euler_riem_lax_2x). The mean difference of
-- the cell averages of E from the unlimited run is 0.58% of the mean E, and from the Lax run 1.18%.
-- The initial condition is symmetric about the diagonal; the cell averages of the final frame
-- depart from that symmetry by 8.0e-6 in L1 of E, relative to the L1 norm of E (below 5e-11 without
-- the limiter); the departure grows from round-off, and all of it lies in x, y > 0, 70% within 0.1
-- of the diagonal.
-- Reference: L. Del Zanna & N. Bucciantini (2002), Astron. Astrophys. 390, 1177.

local Vlasov = G0.Vlasov
local SrUltraRelEuler = G0.Vlasov.Eq.SrUltraRelEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 4.0 / 3.0 -- Adiabatic index.

e_ul = 3.0 -- Rest-frame energy density (upper-left).
vx_ul = 0.99 -- Velocity (x-direction, upper-left).
vy_ul = 0.0 -- Velocity (y-direction, upper-left).

e_ur = 8.288961e-3 -- Rest-frame energy density (upper-right).
vx_ur = 0.0 -- Velocity (x-direction, upper-right).
vy_ur = 0.0 -- Velocity (y-direction, upper-right).

e_ll = 3.0 -- Rest-frame energy density (lower-left).
vx_ll = 0.0 -- Velocity (x-direction, lower-left).
vy_ll = 0.0 -- Velocity (y-direction, lower-left).

e_lr = 3.0 -- Rest-frame energy density (lower-right).
vx_lr = 0.0 -- Velocity (x-direction, lower-right).
vy_lr = 0.99 -- Velocity (y-direction, lower-right).

-- Simulation parameters.
Nx = 128 -- Cell count (x-direction).
Ny = 128 -- Cell count (y-direction).
x_lower = -1.0 -- Lower boundary (x-direction).
y_lower = -1.0 -- Lower boundary (y-direction).
Lx = 2.0 -- Domain size (x-direction).
Ly = 2.0 -- Domain size (y-direction).
poly_order = 1 -- Polynomial order.
basis_type = "serendipity" -- Basis function set.
time_stepper = "rk3" -- Time integrator.
cfl_frac = 0.9 -- CFL coefficient.

t_end = 0.8 -- Final simulation time.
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
  lower = { x_lower, y_lower },
  upper = { x_lower + Lx, y_lower + Ly },
  cells = { Nx, Ny },
  cflFrac = cfl_frac,

  basis = basis_type,
  polyOrder = poly_order,
  timeStepper = time_stepper,

  -- Decomposition for configuration space.
  decompCuts = { 1, 1 }, -- Cuts in each coodinate direction (x- and y-directions).

  -- Boundary conditions for configuration space.
  geometry = Vlasov.Geometry.new {
    topology = { -- Kind of the edges of each direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- x-direction.
      { lower = G0.Topology.Physical, upper = G0.Topology.Physical }, -- y-direction.
    },
  },

  -- Fluid.
  fluid = Vlasov.FluidSpecies.new {
    equation = sr_ultra_rel_euler,
    limitFluid = true, -- Characteristic slope limiter (before the positivity limiter).

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local e, vx, vy
      if y > 0.0 then
        if x < 0.0 then
          e, vx, vy = e_ul, vx_ul, vy_ul
        else
          e, vx, vy = e_ur, vx_ur, vy_ur
        end
      else
        if x < 0.0 then
          e, vx, vy = e_ll, vx_ll, vy_ll
        else
          e, vx, vy = e_lr, vx_lr, vy_lr
        end
      end

      -- Conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
      return SrUltraRelEuler.consVars(sr_ultra_rel_euler, e, vx, vy, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
