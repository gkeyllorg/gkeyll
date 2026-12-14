-- Two-dimensional relativistic Riemann problem (Del Zanna & Bucciantini 2002; section 4.7 of
-- Mignone & Bodo 2005) with the DG SR Euler solver (2x, polynomial order 1, vertex positivity
-- limiter only), an ideal gas, gas_gamma = 5/3, and the HLLC flux, on [-1, 1]^2 with 128 x 128
-- cells to t = 0.8. Quadrants (rho, v_x, v_y, p): (5.477875e-3, 0, 0, 2.762987e-3) for x, y > 0;
-- (0.1, 0.99, 0, 1) for x < 0 < y; (0.5, 0, 0, 1) for x, y < 0; (0.1, 0, 0.99, 1) for y < 0 < x.
-- Rho is the rest-frame density. The lower-left quadrant is bounded by two tangential
-- discontinuities and a jet emerges along the main diagonal. The DG twin of
-- moments/creg/rt_sr_euler_riem_2d.c.
-- In the final frame the Lorentz factor on the diagonal at x = y = -0.2 is 12.9 (rho = 0.0287, from
-- the primitive-variable expansions), against 12.3 with rt_dg_sr_euler_riem_hll_2x and 12.3 with
-- rt_dg_sr_euler_riem_lax_2x. The three fluxes give Lorentz factors there within 5% of each other,
-- where the finite-volume twins (256 x 256 cells) give 14.9 (HLLC), 3.51 (HLL) and 2.99 (Lax). The
-- largest Lorentz factor of the cell averages is 24.6; rho ranges from 5.43e-3 to 1.399. The
-- solution is symmetric about the diagonal; the cell averages of the final frame depart from that
-- by less than 5e-9 in L1 of rho.
-- References: L. Del Zanna & N. Bucciantini (2002), Astron. Astrophys. 390, 1177; A. Mignone & G.
-- Bodo (2005), Mon. Not. R. Astron. Soc. 364, 126.

local Vlasov = G0.Vlasov
local SrEuler = G0.Vlasov.Eq.SrEuler

-- Physical constants (using normalized code units, c = 1).
gas_gamma = 5.0 / 3.0 -- Adiabatic index.

rho_ul = 0.1 -- Rest-frame mass density (upper-left).
p_ul = 1.0 -- Pressure (upper-left).
vx_ul = 0.99 -- Velocity (x-direction, upper-left).
vy_ul = 0.0 -- Velocity (y-direction, upper-left).

rho_ur = 5.477875e-3 -- Rest-frame mass density (upper-right).
p_ur = 2.762987e-3 -- Pressure (upper-right).
vx_ur = 0.0 -- Velocity (x-direction, upper-right).
vy_ur = 0.0 -- Velocity (y-direction, upper-right).

rho_ll = 0.5 -- Rest-frame mass density (lower-left).
p_ll = 1.0 -- Pressure (lower-left).
vx_ll = 0.0 -- Velocity (x-direction, lower-left).
vy_ll = 0.0 -- Velocity (y-direction, lower-left).

rho_lr = 0.1 -- Rest-frame mass density (lower-right).
p_lr = 1.0 -- Pressure (lower-right).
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
sr_euler = SrEuler.new { eos = G0.SrEulerEOS.Ideal, gasGamma = gas_gamma, rpType = G0.SrEulerRP.HLLC }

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
    equation = sr_euler,

    -- Initial conditions function.
    init = function (t, xn)
      local x, y = xn[1], xn[2]

      local rho, p, vx, vy
      if y > 0.0 then
        if x < 0.0 then
          rho, p, vx, vy = rho_ul, p_ul, vx_ul, vy_ul
        else
          rho, p, vx, vy = rho_ur, p_ur, vx_ur, vy_ur
        end
      else
        if x < 0.0 then
          rho, p, vx, vy = rho_ll, p_ll, vx_ll, vy_ll
        else
          rho, p, vx, vy = rho_lr, p_lr, vx_lr, vy_lr
        end
      end

      local W = 1.0 / math.sqrt(1.0 - vx * vx - vy * vy) -- Lorentz factor.

      -- Conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
      return SrEuler.consVars(sr_euler, rho, p / rho, W * vx, W * vy, 0.0)
    end,

    bcx = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } }, -- Copy boundary conditions (x-direction).
    bcy = { lower = { type = G0.SpeciesBc.bcCopy }, upper = { type = G0.SpeciesBc.bcCopy } } -- Copy boundary conditions (y-direction).
  },

  skipField = true,
}

-- Run application.
vlasovApp:run()
